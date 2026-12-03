# Figure 4, its G/H enlarged companion and Figure S6: matched four-stage preprocessing ablation

This guide covers three published files. They share one dataset, one scoring table and one set of image sections.

| Published file | What it is | sha256 at `FIGREPO_COMMIT` | Build command |
|---|---|---|---|
| `figures/figure_4.pdf` | Main Figure 4, panels A–H (174 × 279 mm) | `706be4a052313f6d8ed16e3720ab337a58640f2dccd2a3ad61f0460b9537c1f7` | `uv run bfs-figures figure-4` |
| `figures/figure_4_montage.pdf` | Figure 4G/H enlarged companion, all four cohorts (254 × 237 mm, review profile) | `5699871d0af9024df5c2ca30df5f5e1e25be494920fe104a626814c216e368ae` | `uv run bfs-figures figure-4-montage` |
| `figures/supp_figure_6.pdf` | Figure S6, four-stage preprocessing overlays (174 × 187 mm) | `b3283672531d667672a163ac7f8ed0f91e64584a9ccd4e83df07aa882a4ddfcc` | `uv run bfs-figures supp-figure-6` |

Each `.ai` file is a byte copy of its `.pdf`. The `.svg` files are not byte-stable; see tier 1. At the earlier figures
repository's PR #8 head (2026-10-27), where the rest of this guide was checked, the three PDFs were `fa28318d…`,
`c13b1418…` and `e8401df4…` (a past check).

**Figures repo of the checks.** The earlier private figures repository, bfs-paper-figures PR #8, branch
`docs/manuscript-review-sync`, head **958e372ae927** (all hashes and commands in this guide were checked there on
2026-10-27; today's figures repository is AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`, see [the tiers](#regenerate-three-tiers); what figures main publishes now is in the
[status section](#status-on-bfs-main-1f79d49aa-2026-11-12)).
- The Figure 4 data (`data/figure4_ablation_2026-09-23/`, `data/figure4_overlays/`), the scoring and staging
  scripts, and `docs/figure4-*.md` are byte-unchanged since `1ad05aa78`, the commit the first version of this
  guide was written against.
- Build entry points: `src/bfs_figures/workflows/figures/{figure_4,figure_4_montage,supp_figure_6}.py`. S6 is
  `related_supplements.render(6)`.
- Drawing code: `library/visualize/matched_ablation.py` (A–F) and `library/visualize/ablation_overlays.py` (G/H, the
  montage and S6, all through `load_example` + `stage_panel`).
- **Figure 4 changed on 2026-10-22.** `c92c3ba` changed the E/F depth-axis ticks from every 50 µm to every 20 µm
  (`matched_ablation.depth_panel`). That turned `0a40bf84…` (provenance v20–22, the hash the first version of this
  guide recorded) into `fa28318d…` (v23–25, published in `9e99b9a`). Rendered at 150 dpi, the two PDFs differ only
  in two thin bands that hold the E/F depth-axis ticks (0/50/100 became 0/20/…/120). The montage has been
  `c13b1418…` since v3 (built at `086a933`, 2026-09-24), and S6 has been `e8401df4…` since v18 (built at
  `b7f36a3`; published in `cbc2069`).

**Datasets.** 100 single-timepoint Nikon spinning-disk stacks: 4 cohorts × 25 scenes (cohort = compartment × irradiance).

| Cohort | Records | Compartment / model input | Irradiance | Acquisition (ND2, from the project file list) | Source project (`F:`) | Voxel z/xy µm |
|---|---|---|---|---|---|---|
| F2-H | F2-H-S00..S24 | H2B nuclei, C1 | 1,820 mW/cm² at 640 nm | `\\allen\programs\allencell\data\proj0\643\...\3500008161_20251118_Nikon1_25.23_40.6.nd2` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/Project_3.13_single tp_25%_488_40.6%_640` | 0.5 / 0.161888 |
| F2-L | F2-L-S00..S24 | H2B nuclei, C1 | 224 mW/cm² at 640 nm | `\\allen\aics\lumenoid\assay_optimization\data\3500008568_Nikon1_20260501\3500008568_20260501_25_5.nd2` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/single_tp_3500008568_20260501_25_5` | 0.5 / 0.1625 |
| F3-H | F3-H-S00..S24 | CAAX cells, C0 + H2B C1 | 1,120 mW/cm² at 488 nm | the same ND2 as F2-H (preprocessed separately, with different crops) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/CAAX_FineTuning` | 0.5 / 0.161888 |
| F3-L | F3-L-S00..S24 | CAAX cells, C0 + H2B C1 | 140 mW/cm² at 488 nm | `\\allen\programs\allencell\data\proj0\886\...\3500008161_20251118_Nikon1_3.15_40.6.nd2` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640` | 0.5 / 0.1625 |

Ablation run folder: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923` (`/mnt/f/...` in WSL; read-only). The raw and restored
arms reuse the Fig 2/3 matched-benchmark masks (step 2 lists exactly where each one lives).

The design: 2 fine-tuned models (CPSAM, cpdino; both trained on restored inputs) × 4 cumulative stages
(raw, black reference `br`, + z attenuation `br_atten`, + denoising `restored`) × 100 stacks = **800 scored cases**.
In the final table:
- **396** are new br/br_atten predictions from the 40 primary GPU jobs;
- **396** are raw/restored masks reused from Figs 2/3;
- **8** are full-field (no-ROI) re-runs of CAAX F3-H-S10, one per model × stage, that replace the original rows.

`scoring_status.json` counts 400 "new" cases because it includes the 4 br/br_atten corrections.

**The files published now are not the PR #8 files above** (2026-11-12). PR #17 (`4955410`, 2026-10-30)
republished all three from masks regenerated on BFS main `defadd9e6`, and #20 (`f3e7b1e`, 2026-11-08) redrew
the contour keys of Figure 4 and the companion. See the next section.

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
| Figure 4 | `bfs-figures figure-4`, 18 s; with the comparison: `verification/tier1/run.sh` | In `$FIGREPO` (AllenCell/bfs2-paper-figures at `FIGREPO_COMMIT`): `uv run python scripts/rebuild_from_vast.py` re-derives into `results/from_vast/` the nine committed tables that are computed from processed outputs on VAST and reports each as identical or DIFFERENT (`--list` names them and their VAST sources). For Figure 4 it covers `figure4_overlays` (`data/figure4_overlays`, read by Figure 4, its montage and S6), from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{fig2,fig3}`: `uv run python scripts/rebuild_from_vast.py --only figure4_overlays`. The ablation tables `data/figure4_ablation_2026-09-23` are not covered; they come from the BFS runs (tier 3), and the archived `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig4` outputs feed no covered table. `uv run python scripts/rebuild.py` then builds the figures from the committed tables. `verification/rescore.py` repeats the 31-case rescore and `verification/tier1/restage_overlays.sh` the earlier overlays (from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923`). The `figure_4` stager (32 segment and 4 preprocess projects) has not been fed from VAST. The republish's `assemble.sh` and [`../regen/jobs/fig2_4/v5/fig4/bin/build_figures.sh`](../regen/jobs/fig2_4/v5/fig4/bin/build_figures.sh) is the historical record of how the published Figure 4 data were first assembled: it needs the earlier private figures repository at `958e372` and workstation folders, so it is not a route | Headless or Beaker `fig4_F3L_cpsam_br_atten`, `fig4_rep_F2`, `fig4_rep_F3_dino`, `fig4_rep_F3_sam_br`, `fig4_rep_F3_sam_atten` (and `fig4_rep_F3_dino_fix`, only in the queue session's tree); all collected by 2026-11-16, post steps exited 1 |
| Figure 4G/H companion | `bfs-figures figure-4-montage`, 18 s | `verification/tier1/restage_overlays.sh` (CPU); stager `figure_4` | as Figure 4 |
| Figure S6 | `bfs-figures supp-figure-6`, 19 s | In `$FIGREPO`: `uv run python scripts/rebuild_from_vast.py --only figure4_overlays` (as Figure 4); `verification/tier1/restage_overlays.sh` (CPU); stager `figure_4` | as Figure 4 |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_4.pdf` = `.ai` | `706be4a052313f6d8ed16e3720ab337a58640f2dccd2a3ad61f0460b9537c1f7` |
| `figures/figure_4_montage.pdf` = `.ai` | `5699871d0af9024df5c2ca30df5f5e1e25be494920fe104a626814c216e368ae` |
| `figures/supp_figure_6.pdf` = `.ai` | `b3283672531d667672a163ac7f8ed0f91e64584a9ccd4e83df07aa882a4ddfcc` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figures 4 and S6: every `fig4_rep_*` route was collected, `fig4_rep_F3_dino_fix` included, but both post steps of `fig4_rep_F3_sam_atten` (`post.py fig4` and `post.py final`) exited 1, so the chain was not assembled, scored or drawn. Those results have not been compared in this guide yet.

BFS main `1f79d49aa` is v2.41.0 (`b41d11e6e`) plus two docs and dependency-sync commits:
`git diff v2.41.0 1f79d49aa -- bfs2` is empty. Every check in this section ran on the CPU on 2026-11-12. Those
that read BFS used a clean checkout of `1f79d49aa` and `/home/derekt/envs/bfs2-t114`; the others read the
figures repo with `git show`, or F: and D:. The scripts and their outputs are in
[`verification/main_1f79d49aa/`](verification/main_1f79d49aa/). **No Figure 4 route ran on a GPU on
`1f79d49aa`.**

### What the published files were built from

| Display item | Published file (figures main `b9e05d5`) | Built at | Masks | Stage images |
|---|---|---|---|---|
| Figure 4 | `figure_4.pdf` `5d7e8ded…` | figures #20, `f3e7b1e` (2026-11-08). Contour-key swatches and AP labels, artwork only | All 800 cases come from the republish run on BFS main `defadd9e6` (TensorRT 11.4, `seg_roi_extend_dim_edges=False`): 404 Figure 4-only masks, plus 200 Figure 2 and 196 Figure 3 masks of the same run. Data from PR #17 (`0e01bf1`) | The archived stacks of the four source projects (step 1), used as frozen inputs. Never rerun |
| Figure 4G/H companion | `figure_4_montage.pdf` `5699871d…` | `f3e7b1e` | as Figure 4 (`data/figure4_overlays/`) | as Figure 4 |
| Figure S6 | `supp_figure_6.pdf` `b3283672…` | PR #17 full rebuild, `2213d1b` (2026-10-30). #20 did not change it | as the companion | as Figure 4 |

- **The earlier files.** PR #8 head `958e372` published `fa28318d…`, `c13b1418…` and `e8401df4…`; tier 1 below
  checks those. PR #17 (`4955410`) published `a8f87740…`, `4b3e0d57…` and `b3283672…`.
  `published_vs_republish.out` lists every hash; each `.ai` equals its `.pdf`.
- **The published data is the republish's.** All 28 files of `data/figure4_ablation_2026-09-23/` and
  `data/figure4_overlays/` at `b9e05d5` are byte-identical to
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig4/stage/` (`published_vs_republish.out`).
- **The archived harness is unchanged.** The 14 files in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/republish_v5/` equal their recorded sha256 and their
  originals on D: (`republish_v5_sums.out`).

Mean AP@0.5 over 25 scenes, PR #8 → published now (`ap50_means.out`). Both are recomputed from their
`stack_scores.csv`, and each equals its own `model_summary.csv` within 1.1e-16:

| Cohort | Model | raw | br | br_atten | restored |
|---|---|---|---|---|---|
| H2B high | cpsam | 0.7274 → 0.6568 | 0.7377 → 0.6710 | 0.8124 → 0.7396 | 0.9602 → 0.9574 |
| H2B high | cpdino | 0.8229 → 0.8231 | 0.8083 → 0.8084 | 0.8451 → 0.8449 | 1.0000 → 1.0000 |
| H2B low | cpsam | 0.1709 → 0.0078 | 0.2020 → 0.0120 | 0.2374 → 0.0274 | 0.9496 → 0.9482 |
| H2B low | cpdino | 0.1628 → 0.1619 | 0.3529 → 0.3527 | 0.3852 → 0.3851 | 1.0000 → 1.0000 |
| CAAX high | cpsam | 0.8978 → 0.9018 | 0.9006 → 0.9024 | 0.9155 → 0.9251 | 0.9725 → 0.9752 |
| CAAX high | cpdino | 0.9129 → 0.9124 | 0.9119 → 0.9120 | 0.9310 → 0.9307 | 1.0000 → 1.0000 |
| CAAX low | cpsam | 0.8342 → 0.8360 | 0.8222 → 0.8183 | 0.8301 → 0.8328 | 0.9622 → 0.9680 |
| CAAX low | cpdino | 0.8598 → 0.8603 | 0.8478 → 0.8487 | 0.8584 → 0.8590 | 1.0000 → 1.0000 |

- **cpdino** moves by at most 0.0009.
- **cpsam** on raw, br and br_atten H2B falls. The published TensorRT 10 FP16 engines overflowed in SAM's neck
  LayerNorm, and #864 fixed the export ([why](../regen_main/README.md#why-main-differs-in-one-paragraph)).
- **One empty prediction.** F2-L-S01 cpsam raw finds no nuclei. It is registered in the figures repo's
  `DIAGNOSED_EMPTY_PREDICTIONS`.

### Can a commit since `df2b8ce56` change these routes?

- **Segmentation: no change for these inputs.** `git diff v2.40.0 1f79d49aa -- bfs2/segmentation` is empty, so
  the v2.40.0 Beaker image runs main's segmentation code. The changes between `df2b8ce56` and v2.40.0 are these:
  - **#879 and #882** act only on a single-plane input or on `2d_stitched`. Every Figure 4 pin runs `3d_flows` on
    stacks.
  - **`_trt_in_channels`** now gives 1 channel for nuclei and 2 for cyto, the values the old rule already gave
    `3d_flows`.
  - **#894** wraps the TensorRT import.
  - **#873** sizes host-RAM budgets from a container limit. It changes memory planning only, and nothing on this
    workstation, which has no limit.

  None of these is expected to change a Figure 4 mask. This was not measured.
- **Registry: no change to these CSVs.** Between `df2b8ce56` and `1f79d49aa`, 43 keys were added, none removed,
  and no default changed (`registry_diff.out`). The only added keys on a Figure 4 path are
  `selfcal_reference_tp` (blank = no change) and `track_reclaim_lag_frames` (tracking).
- **#900, z-attenuation: not with the main pins.** It changes `compute_z_gain` only inside
  `if extent_authoritative and debris_mask and debris_clamp_fit_end`.
  - All four `../regen_main/preprocessing/pins/*_main.csv` pins set `zatt_debris_clamp_fit_end=False`, so #900
    cannot change a br_atten stack made with them.
  - The as-run pins in `paper_params/preprocessing/` lack the row. Main applies its defaults:
    `zatt_debris_clamp_fit_end`, `zatt_debris_mask` and `zatt_trust_crop_extent` are all True. With those pins
    #900 can change z-attenuation. They already did not reproduce the published z-attenuation on main, which is
    why the main pins exist.
- **Other preprocessing commits do not apply.**
  - #902 adds `selfcal_reference_tp`, which is blank by default. F3-H is the only selfcal cohort, and it has one
    timepoint per scene.
  - #872 changes only which physical GPU the CP3 denoise child runs on.
  - #880 concerns TIFF-folder inputs, and every cohort reads an ND2.
  - Denoising was never bit-reproducible, even on the original code (mean |Δ| 0.08–2.3 ADU,
    [`../regen_main/preprocessing/RESULTS.md`](../regen_main/preprocessing/RESULTS.md)).
- **#903, #893, #897** (tracking, features, classifier) are not on a Figure 4 path.

**Nothing on `1f79d49aa` is expected to change the published Figure 4 data, the companion or S6.**

### Route status on `1f79d49aa`

One table serves all three items: they share the data, the routes and the build step. A route that ran on a GPU
on the v2.40.0 Beaker image ran main's segmentation code (above).

| Route | Tier | Status on `1f79d49aa` | Evidence |
|---|---|---|---|
| Rebuild the PR #8 files (`verification/tier1/run.sh`, `EXPECT_SET=pr8`, the default) | 1 | valid_static: byte-identical on 2026-10-27, and it reads only the figures repo | `tier1/run.out` |
| Rebuild the files published now (`EXPECT_SET=main FIGREPO=<checkout of b9e05d5>`) | 1 | fixed: `run.sh` gained the option and the hashes on 2026-11-12. **Not run here**: no figure is built during the S10 benchmark or a figure freeze. Figures PR #29 reports all three identical (byte) when rebuilt from its staged data | `published_vs_republish.out`; PR #29's "End-to-end check" |
| Restage the overlays from F: (`tier1/restage_overlays.sh`) | 2, CPU | valid_static for the PR #8 overlays only (it reads `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923`). The overlays published now come from `republish_v5\fig4\bin\stage.py` | `tier1/restage_overlays.out` |
| Score, assemble and stage the published data (`republish_v5\fig4\assemble.sh`) | 2, CPU | valid_static, on this workstation only (it reads D: and F:). The archived harness equals D:, and its stage equals figures main (28/28) | `published_vs_republish.out` |
| Preprocessing, `bfs batch` with the `*_main.csv` pins (Figure 2 and 3 guides) | 2 | valid_static. F2-L and F3-L ran on a GPU on `df2b8ce56` (2026-11-01), and #900 cannot reach these pins. F2-H br cannot be regenerated (a reader bug in the published run, fixed by #111), and denoising is not bit-exact. The republish therefore reads the archived stacks | `registry_diff.out`; [preprocessing RESULTS](../regen_main/preprocessing/RESULTS.md) |
| Preprocessing, GUI | 2 | valid_static: CPU-checked only. Since `df2b8ce56` the Preprocess page gained assistant-button hooks and new help text for the debris clamp. Load Data gained plate columns and the single-plane method switch, which does nothing for a z-stack | — |
| Segmentation, `bfs batch` ([Headless](#headless-bfs-batch) below) | 2 | valid_static. `batch` and `tune` route through `CSVParityBFS2CLI`, and `--stages`/`--output-dir` exist. The 40 `four_columns.py` copies (10 pins × 4 arms) built on `1f79d49aa` have every key registered or removed by the migration, and every method, boundary mode, tile grid and input-source label valid. The arm labels are keys of `_source_to_folder`. Not run | `four_columns_arms.out`, `pins_vs_registry.out` |
| Segmentation, GUI | 2 | valid_static: the **Nuclei/Cell/Segmentation Input Source** controls are at `segment.py` lines 531–554 | — |
| Beaker validation `fig4_F3L_cpsam_br_atten` (`../regen/routes/validation.yaml`) | 2 | valid_static. It ran on v2.40.0 on 2026-11-09 (177 min, workload `01M705R78H39A2Y8JWYMYYZT3G`) and was delivered and verified to VAST `2026-11-08_fig4_F3L_cpsam_br_atten_v2.40.0`. The queue recorded no comparison, and its `REGEN_REPORT.md` was not read here (VAST is not mounted in WSL). On the `df2b8ce56` image it matched 11,331 of 11,336 cells | `REGEN_QUEUE.md` |
| Beaker regeneration chain `fig4_rep_*` (`../regen/routes/fig2_4.yaml`) | 2 | broken_open: running on v2.40.0. One of its 48 lines failed, and the route that repeats it is not on this branch (next table) | `REGEN_QUEUE.md` |
| Job runner `republish_v5\fig4\bin\run_line.sh` (the run of record) | 2 | not_available on `1f79d49aa`, by design. It refuses any tree but `/home/derekt/bfs_wt/main_v5` at `defadd9e6`. Its `3d_flows` code is main's (above) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/republish_v5/run_line.sh` |
| The PR #8 route (`run_final_benchmark.py supervise`, `ef0a2c2`, TensorRT 10 plans) | 2 | not_available on main. The code is only on branch `archive/fig2-4-ef0a2c2b`, and TensorRT 11 cannot load TensorRT 10 plans | step 0 |
| Plain run folder → figures (`stage_fig4_from_run.py` + `rebuild_from_run.py`, figures PR #29) | 2 → build | valid_static. When checked it was on the open PR #29 branch (`db44e24`), not on figures main; #29 merged on 2026-11-12 as `3cc50a8`. Its combined check rebuilt all three byte-identical from symlinks to the real outputs; no `bfs batch` run of Figure 4 has fed it. It needs four `preprocess` rows (all four chains), 32 `segment` rows, the replacement-scene rows, and 8 `F3-H-full-field` rows with `seg_roi_enable=False` | `scripts/stage_fig4_from_run.py` docstring |

The `fig4_rep` chain on 2026-11-12 (from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`):

| Route | State |
|---|---|
| `fig4_rep_F2` | collected 2026-11-12 10:42 UTC (369 min) |
| `fig4_rep_F3_dino` | collected 17:34 UTC (401 min). Line `fig4_F3_cpdino_br_atten_00` stopped with `OSError [Errno 61]` while its input was restored from S3 to FSx (the queue session's note on its repair route) |
| `fig4_rep_F3_sam_br` | running since 17:36 UTC |
| `fig4_rep_F3_dino_fix` | pending. It reruns that one line, and it exists only in the queue session's uncommitted routes, not on this branch |
| `fig4_rep_F3_sam_atten` | pending. Its posts `post.py fig4` and `post.py final` assemble, score and draw the chain |

- **The repair route is not on this branch.** `assemble.sh` refuses to run until all 48 lines wrote DONE, so
  `post.py fig4` needed `fig4_rep_F3_dino_fix` (collected: `reproduction_runs/2026-11-08_fig4_rep_F3_dino_fix_v2.40.0`).
  It is not ported: the line failed on a full shared filesystem, not on its inputs, and a rerun of
  `fig4_rep_F3_dino` runs it again (finished lines skip themselves). The chain's order (`after:`), the TensorRT
  version check and the checksum-column fix are on this branch since 2026-12-01.
- **The reused Figure 3 masks are there.** `post.py fig4` scores the 196 reused Figure 3 masks from the Figure 3
  chain's last delivery, `fig3_rep_s5`. Its local copy (`/mnt/d/BFS_repro/_staging/2026-11-08_fig3_rep_s5_v2.40.0`)
  holds all 400 Figure 3 cases with DONE. That includes the 100 F3-L cpsam and cpsam_v2 cases of
  `fig3_rep_L_cpsam` and `fig3_rep_L_cpsam_v2`, which ended in errors on 2026-11-11: they ran at once in one run
  folder and overwrote each other's `SHA256SUMS`.
- **`post.py final` reruns the Figure 3 assembly.** That assembly exited 139 in the chain's own post `post.py
  fig3`, a segfault in `assemble.py` after it had scored 50 of 50 stacks. So `final`, which builds Tables S1–S2 and
  the graphical abstract, cannot finish until that crash is fixed.

### What remains

- **Rebuild the files published now: done 2026-11-16, and again 2026-11-17 at the regenerated build commit.**
  `verification/tier1/run.sh` at `FIGREPO_COMMIT`, with its single expected set (unchanged by the regeneration), gave
  all three PDFs (and `.ai`) BYTE-IDENTICAL and the SVGs equal after normalisation
  ([`../verification_2026-11-16/guide_tier1_scripts.out`](../verification_2026-11-16/guide_tier1_scripts.out)).
- **No GPU run on `1f79d49aa` itself.** The closest is the v2.40.0 Beaker image, whose segmentation code is
  main's.
- **The Beaker chain needs its owner** (the queue session):
  - run `fig4_rep_F3_dino_fix`, then `fig4_rep_F3_sam_atten` and its posts (all collected by 2026-11-16);
  - fix the Figure 3 assembly crash before `post.py final` (fixed in the queue's `post.py`, on this branch since
    2026-12-01);
  - commit the repair route and the queue's v2.40.0 image pins into `../regen/routes/fig2_4.yaml` (the ordering and
    the post fixes are committed; the pins and the one-line repair route are not, see the
    [README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16)).
- **No plain `bfs batch` run has fed Figure 4 end to end.** That needs every `segment` project of the stager
  table above, and figures PR #29 merged.
- **No stage image was regenerated from raw for Figure 4.** The F2-H black reference and every denoised stack
  cannot be regenerated byte for byte. That is why the republish keeps the archived stacks.
- **`D:\BFS_tracking_figure` is no longer on the workstation** (2026-11-12). The 10 segmentation pins are now
  checked against the published job CSVs on F: instead: `pins_vs_job_csvs.out`, 10/10, and
  `pin_sources_present.out`, 11/11 for the other pins and lists. The regen_test report it held (step 2,
  "Bit-exact") is not reachable here. Figures PR #29 says Figure 5's sources moved to VAST
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/`) that day. Whether `paper_params\` and
  `regen_test\` went with them was not checked.

## Tier 1: rebuild the three PDFs from the frozen data (no F:, no GPU)

On a workstation like this one: WSL2 with `uv`, and the Windows Arial fonts at `/mnt/c/Windows/Fonts`.

```bash
git clone "$FIGREPO_URL" "$FIGREPO" && git -C "$FIGREPO" checkout --detach "$FIGREPO_COMMIT"   # once
cd "$FIGREPO"
uv sync --frozen --extra images      # plain `uv sync --frozen` is NOT enough (see below)
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures figure-4          # ~36 s
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures figure-4-montage  # ~30 s
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures supp-figure-6     # ~30 s
# outputs: results/<today>/{figure_4,figure_4_montage,supp_figure_6}/<stem>.{pdf,ai,svg} + provenance.json
sha256sum results/*/figure_4/figure_4.pdf results/*/figure_4_montage/figure_4_montage.pdf \
          results/*/supp_figure_6/supp_figure_6.pdf
```

Or run `FIGREPO=<that checkout> bash <BFS checkout>/reproducibility/fig4_ablation/verification/tier1/run.sh`. It
does the sync (with `--extra images`), the three builds, the comparison with `git show <commit>:figures/<stem>.pdf`,
the expected hashes in the table above, and the SVG check. Call the scripts with `bash`: a fresh clone of the BFS
repo does not keep their executable bit.

**Which files it compares with.** `run.sh` compares the builds with `$FIGREPO/figures/` at the checked-out commit;
at `FIGREPO_COMMIT` those are the published files. Its built-in hash set is the published files of `FIGREPO_COMMIT`
(`706be4a0…`, `5699871d…`, `b3283672…`). Before 2026-11-16 the script carried two sets, now past checks: the PR #8
files of 2026-10-27 (the default then), and `EXPECT_SET=main`, the files on the earlier repository's main `b9e05d5`
on 2026-11-12 (`5d7e8ded…`, `5699871d…`, `b3283672…`; [status](#status-on-bfs-main-1f79d49aa-2026-11-12)), which was
not run then: no figure was built while the S10 benchmark ran.

**Expected result: all three PDFs (and `.ai`) are byte-identical to the published files.** Checked here on 2026-10-27 (a past check, at bfs-paper-figures `958e372`):
- **Plain checkout.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/run.out`: three times `BYTE-IDENTICAL`.
- **Acquisition mounts hidden.** D:, E:, F:, `/mnt/allen` and `/mnt/vast_models` were replaced by empty tmpfs, and
  the outputs were again identical: `verification/tier1/hidden_drives.sh` / `.out`.
- **The figures repo's own checker.** `scripts/verify_figure4_overlays.py` rebuilds Fig 4 and the montage in an
  isolated copy with F: opens blocked by an audit hook, and runs the layout checker. Result: PASS, 0 layout
  failures. Its record is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/figure4-overlay-verification_2026-10-27.json`. Run it from the
  figures checkout after the builds above, because it compares with the newest `results/<date>/` build:
  `uv run --frozen --extra images python scripts/verify_figure4_overlays.py`.
  - **It overwrites a tracked file.** The script writes its report to `docs/figure4-overlay-verification.json` in
    the figures checkout. That file is committed there, so the run leaves the checkout modified. Copy the new file
    somewhere else if you want to keep it, then restore the committed one:
    `git -C <FIGREPO> restore docs/figure4-overlay-verification.json`. The 2026-10-27 record above is such a copy.

Environment of this check: Python 3.13.12 (the uv venv), numpy 2.5.2, matplotlib 3.11.1, pandas 2.3.3,
scipy 1.18.1, scikit-image 0.26.0, pypdf 6.16.2, `uv.lock` sha256 `fa624b00…`. The fonts were Arial
`arial.ttf` `5f9f2d81…` and `arialbd.ttf` `3680a1bb…`, the same hashes as the recorded 2026-09 builds.

Byte identity was shown only with those two Arial files, which matplotlib resolved here. `settings/style.py` also
accepts Avenir, Avenir Next, Liberation Sans, Helvetica and Nimbus Sans, and any of them changes the PDF bytes.
Check `findfont` (EVIDENCE) before comparing hashes. Other platforms and font files were not tested.

**SVGs are not byte-reproducible, by design of matplotlib, but their drawn content is.** Every build writes a
`<dc:date>` timestamp and clip-path ids from a random per-process salt (`svg.hashsalt` is unset). After removing
the date and renumbering ids in order of first appearance (`verification/tier1/normalize_svg.py`), the rebuilt
and published SVGs are identical for all three figures (`run.out`). This is also why `figures/BUILD.json` and
`figures/provenance/*.json` record a different SVG hash at every rebuild while the PDF hash stays fixed.

**Why `--extra images` is required.** `ablation_overlays.py` imports `nuclear_orthogonal.py`, which imports
`skimage` at module level. After a plain `uv sync --frozen` all three commands fail with
`ModuleNotFoundError: No module named 'skimage'` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/plain_sync_missing_skimage.out`). The
figures repo README says this extra is needed "only by the workflows that read masks or intensity volumes", which
is not true for these three.

## Where every number and image comes from

The only number printed in the panels is the 0.743 reference line. Every plotted value is read from committed
tables in `data/figure4_ablation_2026-09-23/`, which are byte-identical to `F:\BFS_figure4_ablation_20260923\tables\`.

| Panel | Plotted | Table -> code |
|---|---|---|
| Fig 4 A, B (H2B high/low), C, D (CAAX high/low) | AP vs IoU 0.50–0.95, scene mean ± SEM over 25 scenes, 2 models × 4 stages | `ap_per_stack.csv` (8,000 rows: 800 cases × 10 thresholds) -> `matched_ablation.ap_panel` (`groupby(iou_threshold).ap.agg(mean, sem)`); `check_coverage` asserts 800 cases, 25 scenes per group, and no empty prediction |
| Fig 4 E | % of retained references with best-overlap IoU < 0.5, per 10 µm reference-z-centroid bin; bins with n_reference ≥ 30 | `miss_volume_by_depth.csv` column `reference_missed_pct` -> `depth_panel` |
| Fig 4 F | mean (best-overlap predicted volume / reference volume) %, for detected references only; bins with n_detected ≥ 30 | same table, `volume_ratio_mean_pct` -> `depth_panel` |
| Fig 4 G, H | native XY/XZ/YZ sections of F2-L-S21 (z = 85 µm) and F3-L-S00 (z = 95 µm): stage image + CPSAM mask (yellow) vs reference (magenta) | `data/figure4_overlays/{F2-L-S21,F3-L-S00}.npz` + `metadata.json` |
| Montage A–D, S6 A–D | the same drawing for all four cohorts: F2-H-S24 and F2-L-S21 (H2B, z = 85 µm), F3-H-S00 and F3-L-S00 (CAAX, z = 95 µm); columns raw, + black reference, + z attenuation, + denoising | all four `data/figure4_overlays/*.npz` + `metadata.json`, and `stack_scores.csv` (checked, not drawn) |
| (summary, not plotted) | AP50 mean/std per group | `model_summary.csv`, `stack_scores.csv` |

**What `load_example` checks before drawing.** It runs for each overlay panel, in Fig 4 G/H, the montage and S6:
- the `stack_scores.csv` sha256 equals `metadata.json`'s `scores_sha256` (`12a7ccae…`);
- the reference sha256 and all four CPSAM prediction sha256 equal their `stack_scores.csv` rows;
- the eligible-label counts equal `n_reference` / `n_prediction_scored`;
- each `.npz` file hashes to its recorded `asset_sha256`.

So the overlays cannot silently drift from the scored masks. The montage and S6 use the same scenes and planes as
Figs 2/3. The deep saved plane is drawn, and the shallow plane is kept in the archives. Display windows are the
1st/99.5th (H2B) or 1st/99.7th (CAAX) percentile over both saved XY planes of each stage.

| Example | Archive (sha256) | Reference mask | CPSAM masks (raw / br / br_atten / restored) | Stage images | AP50 raw / br / br_atten / restored |
|---|---|---|---|---|---|
| F2-H-S24 (1,820) | `F2-H-S24.npz` `c638d994…` | `FF/jobs/F2_cpdino_restored_00/runs/F2-H-S24/nuclei.tif` `c6a8ec3d…` (272 labels) | `FF/jobs/F2_cpsam_raw_00` `6a74c326…` / `F4/jobs/F2_cpsam_br_20` `676ab134…` / `F4/jobs/F2_cpsam_br_atten_20` `11f320d2…` / `FF/jobs/F2_cpsam_restored_00` `de431a74…` | raw and restored from `Training\…_nuclei_train\`, br and br_atten from `preprocessed\`, all C1 | 0.8368 / 0.8123 / 0.8776 / 0.9926 |
| F2-L-S21 (224) | `F2-L-S21.npz` `6cf0d9ed…` | `FF/jobs/F2_cpdino_restored_00/runs/F2-L-S21/nuclei.tif` `5056e918…` (219) | `FF/…raw_00` `b2c2ee93…` / `F4/…br_40` `2e00dfec…` / `F4/…br_atten_40` `fba8ecf0…` / `FF/…restored_00` `a45829d6…` | `preprocessed\<stage>\…_S21_C1_T0001.tif` | 0.0647 / 0.1596 / 0.1915 / 0.9013 |
| F3-H-S00 (1,120) | `F3-H-S00.npz` `57cc78b6…` | `FF/jobs/F3_cpdino_restored_00/runs/cpdino/F3-H-S00/a3.09_p-6_normal/cell.tif` `5af22e05…` (309) | `FF/…F3_cpsam_raw_00` `28f51050…` / `F4/…F3_cpsam_br_00` `462b5ec2…` / `F4/…br_atten_00` `f626fde5…` / `FF/…restored_00` `e5f10baf…` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/CAAX_FineTuning/preprocessed/<stage>/…_S0_C0_T0001.tif` | 0.9352 / 0.9352 / 0.9113 / 0.9745 |
| F3-L-S00 (140) | `F3-L-S00.npz` `5a456e23…` | **`ZS/restored/runs/cpdino/F3-L-S00/a3.09_p-6_normal_z2_xy0/cell.tif`** `d46ac9ad…` (614) | **`ZS/raw/…/cpsam/…_z2_xy0`** `c2db8aad…` / `F4/…F3_cpsam_br_20` `7b9eae40…` / `F4/…br_atten_20` `473c73b3…` / **`ZS/restored/…_z2_xy0`** `bd933da7…` | `…3.15%…\preprocessed\<stage>\…_S0_C0_T0001.tif` | 0.8986 / 0.8942 / 0.8824 / 0.9806 |

`FF` = `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921`, `F4` = `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923`, `ZS` = `F:\BFS_CAAX_z_smoothing_20260919`.
Full paths and hashes are in `data/figure4_overlays/metadata.json`.

## Step by step (tiers 2 and 3: raw data -> stage images -> masks -> tables -> archives)

### 0. Environments

- **Preprocessing.** Four different BFS builds, one per source project; see step 1.
- **Inference** (published run): native Windows, 2 × NVIDIA RTX PRO 5000 Blackwell (sm_120), one TensorRT worker
  per GPU.
  - Interpreter: `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`, today with CPython 3.13.13, torch 2.12.1+cu132,
    tensorrt 10.16.1.11, cellpose 4.2.1.1, numpy 2.5.2, tifffile 2026.9.9 and cupy-cuda13x 14.2.0.
    Not verified to be unchanged since 2026-09-23.
  - The `bfs2` code was **not** that venv's install. Both workers assert that `bfs2.__file__` lies under
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS`, a clean worktree on branch `feat/cell-fragment-harmonization` @
    **ef0a2c2b37f9** (`v2.33.0-40-gef0a2c2`).
  - This commit is **not in origin/main**, and no remote-tracking ref of that clone contains it (re-checked
    2026-10-27, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/g2.out`; that clone has not fetched since). It is public, though: it
    is the head of branch **`archive/fig2-4-ef0a2c2b`** of `derekthirstrup/BFS`, pushed 2026-10-27
    (`git fetch origin archive/fig2-4-ef0a2c2b`); the clone these guides were checked in has fetched it as
    `origin/archive/fig2-4-ef0a2c2b` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/rerun_2026-10-27/ef0a2c2_public.out`).
    The clone `C:\dev\BFS_gui_workstation_handoff\BFS` is an alternate source.
  - Hashes of `bfs2/segmentation/orchestrator.py`, `trt_compile.py` and `scripts/caax_parameter_sweep.py` equal
    `provenance/source_hashes.json`, and the workers re-checked them per job.
- **Scoring:** WSL, bfs-paper-figures `scripts/`. Needs the sibling modules `score_matched_benchmark.py`,
  `score_figure2_reference_options.py`, `audit_figure4_current.py` and `render_matched_benchmark.py`. The checks in
  `verification/` ran with `~/miniforge3/envs/bfs2`: Python 3.13.13, numpy 2.4.6, pandas 2.3.3, scipy 1.18.0,
  tifffile 2026.8.16, scikit-image 0.26.0.
- **Figure build:** the uv environment of the figures repo (tier 1).
- **The `bfs` field in `figures/provenance/*.json` is not the inference code.** It reads `bfs 2.32.0 / 458e2bfe`.
  `library/provenance.py` takes it from `origin/main` of whatever local BFS checkout it finds when the figure is
  built.

### 1. Preprocessing (the four stage images)

The stage images were **not** produced by the Fig 4 run. They are earlier BFS preprocessing outputs in each source
project, and Fig 4 uses them as fixed inputs, identified by path + sha256.

| Arm | Image read by the worker | Records of how it was made |
|---|---|---|
| raw | `preprocessed\Raw_Crop\<scene>\<scene>_C{0,1}_T0001.tif` (F2-H: the byte-identical copy `Training\Raw_Crop_nuclei_train\…`) | crop only |
| br | `preprocessed\BROffsetCorrected_Crop\…` | `BR_info.txt` per scene: "Mode: Manual", BR file `br_20251118_Nikon1.nd2` (F2-H, F3-H), `br_20260428.nd2` (F2-L), `br_20251119_Nikon1.nd2` (F3-L) |
| br_atten | `preprocessed\BROffsetCorrected_AttenuationCorrected_Crop\…` | `QC_Diagnostics\{z_fit_params,z_time_gains,time_model_params}.csv` per scene |
| restored | `preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop\…` (F2-H: `Training\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train\…`, byte-identical) | `float_stats*.json` per scene |

**Which BFS run wrote each stage image.** This was established 2026-10-27; the first version of this guide said
the settings were not recoverable. Each project keeps three records:
- `performance_reports\ProcessingLogs\…\preprocessing_*.log`, one per run, carrying the run's request and the full
  CSV parameter block it used;
- `performance_reports\provenance_run\…\provenance_run_*.json`, carrying start/end, stages, BFS version and git commit;
- a `configs\processing_parameters_<run timestamp>.csv` snapshot.

Each stage image was matched to the run whose `[start, end]` window contains its mtime
(`verification/prep_runs.py`, `verification/f2h_prep_windows.py`). The snapshot was then compared with the run log's
CSV block (`verification/match_snapshots.py`). The exact arguments of those calls are in
`verification/prep_checks.sh`; run as `OUT=<new folder> bash verification/prep_checks.sh`, it reproduced all six
recorded outputs byte for byte (`runs_2026-10-27/prep_checks.out`). The pins are byte copies (CRLF, as the runs
wrote them), in `paper_params/preprocessing/`, indexed with every source hash in `INDEX_preprocessing.json` (built by
`verification/build_prep_index.py`). `paper_params/preprocessing/.gitattributes` keeps git from converting them to
LF, which would change every hash in that index.

| Cohort | Run(s) that wrote the images | BFS | Pinned CSV (`paper_params/preprocessing/`) | Strength of the link |
|---|---|---|---|---|
| F2-L | `run_20260624_163345_98844736`, GUI, 16:33:45–16:44:27, all 4 stages, 25 scenes | **2.22.3 @ `c5351fe1`** (on BFS `origin/main`; first tag v2.23.0) | `F2-L_all_stages_run_20260624_163345.csv` `f285dd13…` | **100/100 images in the window; the snapshot equals the logged block (639 values, 0 differ)** |
| F3-L | raw/br/br_atten: `run_20260419_063814_559053f6` (06:38–07:03, denoise off); restored: `run_20260419_071411_20b75427` (07:14–07:45) | **2.8.0**, git commit not recorded | `F3-L_raw_br_br_atten_run_20260419_063814.csv` `e6eed42b…`, `F3-L_restored_run_20260419_071411.csv` `850c694c…` | **100/100 in the windows; each snapshot equals its run's logged block (578 / 579 values, 0 differ)** |
| F3-H | 25 one-scene CLI runs `run_20260809_*`, 15:41–16:28, all 4 stages | **2.30.1**, git commit not recorded (`git_commit: null`) | `F3-H_nearest_snapshot_20260809_150911.csv` `dbbb8088…` | 100/100 in the windows. **No exact snapshot.** This, the closest one, differs from the logged block only in `br_path`, `file_list_csv`, `raw` and `scene`, and lacks `channels`/`tp_start`/`tp_end`. The request's `black_reference_path` (`br_20251118_Nikon1.nd2`) overrides `br_path`. The 25 logs are identical apart from `scene` |
| F2-H | written in `F:\Project_3.13_WinInstaller_allscenes_gui` and copied (same bytes and mtime; S24 checked in all 4 stages). Raw: `run_20260328_232002_4f6e74bc`; br and br_atten: `run_20260329_094350_4ab48b0c`; restored: `run_20260329_114406_87b1ed6c` | **not recorded** (no provenance JSON for these GUI runs) | `F2-H_raw_run_20260328_232002.csv` `efc4a0cd…`, `F2-H_br_br_atten_run_20260329_094350.csv` `f5f73c39…`, `F2-H_restored_run_20260329_114406.csv` `cc3e54a6…` | raw: 25/25 and restored: 25/25 in their windows, snapshots equal their logs (0 differ). **br/br_atten: probable, not proven.** Those images date from 09:43:55–09:46:25, after this run started and before the next one, but its log records no end time or status |

What every cohort shares, from the pins and run requests:
- image-mode black reference with a 100 ADU pixel offset, on channels 0,1;
- `exp` z attenuation (request `z_attenuation_method`), channels 0,1;
- Cellpose 3 `denoise_cyto3` on `br_attenuationcorrected` input, percentile normalisation 1–99;
- auto crop at 115%, threshold percentile 95.

Per-cohort differences:
- `denoise_method`: `selfcal` for F3-H, `constant` for the others.
- `const_ch*` scaling values per cohort (see the pins).
- F3-H used the CP3 env `C:\dev\BFS2_2.30.1_3.13\BFS\.venv-cp3`, and F3-L used
  `C:\dev\BFS2_main_2.8.0_WinInstaller\BFS\.venv-cp3`.

Inputs per run request:
- F2-H and F2-L read their project file lists (F2-L: `paths_csv\file_list_20260624_163324.csv`).
- F3-H read the ND2 by its S3 URL (`https://s3.us-west-2.amazonaws.com/production.files.allencell.org/643/9cb/…/3500008161_20251118_Nikon1_25.23_40.6.nd2`).
- F3-L read `\\allen\programs\allencell\data\proj0\886\…\3500008161_20251118_Nikon1_3.15_40.6.nd2`.

**Regenerating the stage images was not attempted.** It needs GPU denoising, and each cohort ran a different BFS
release (2.8.0, 2.22.3, 2.30.1, and an unrecorded build for F2-H). Bit identity with current main is therefore not
expected. Treat the archived images (hashes below) as the inputs. The pins say what was run; they do not promise
the same bytes.

**Preflight checks** (`prepare_figure4_ablation.py`):
- all 300 br/br_atten input files (83.46 GB) were shape- and sha256-checked, giving `provenance/stage_inputs.json`;
- 450 channel/plane checks (`stage_alignment.json`) found raw − br equal to the same camera-offset pattern at 3
  z planes (max spread 0 ADU) and br/br_atten plane correlation ≥ 0.99181.

Re-hashed here: 8 of those 300 inputs (F2-H-S24, F2-L-S21, F3-L-S00), plus all 16 stage images of the four
overlay examples, during the re-stage in step 5.

### 2. Segmentation (per model × compartment; identical for all four stages)

Pinned CSVs: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig4/` (20 files, indexed in `paper_params\INDEX.json` since
2026-10-16; the previous index is kept as `INDEX.before_fig4_20261016.json`). The ten `*_cellpose.csv` pins and their
index entries (`INDEX_fig4.json`) are also committed here in `paper_params/`. `verification/pin.py` regenerates all
20 from the 800 job CSVs, and on 2026-10-27 the result was byte-identical to D: and to the committed copies.
- **2026-11-12: `D:\BFS_tracking_figure` is no longer on the workstation.** The committed pins are checked against
  the job CSVs their index names instead (`verification/main_1f79d49aa/pins_vs_job_csvs.py`, 10/10).
- **Origin.** Each pin is a copy of a real job CSV, converted from CRLF to LF, with `seg_tile_grid,cellpose` and
  `seg_tile_grid_halo,False` appended, exactly like the Fig 2/3 pins. The `*_anchored.csv` twins differ only in
  `seg_tile_grid=anchored` and are for new work only.
- **Which differences count.** All 800 job CSVs were diffed. Within a configuration, they differ only in
  `project_root` and `seg_gpu_device(s)`, plus `False`/`false` casing of `seg_roi_enable`. The CSV does **not** change
  between stages.

| Pinned CSV (`*_cellpose.csv`) | Applies to | sha256 (pinned file) |
|---|---|---|
| `F4_H2B_cpsam` | 45 H2B records × 4 stages | `76cb9d9d…` |
| `F4_H2B_cpsam_noROI_noStretch` | F2-H-S11, S12, S15, S21 | `b19367a2…` |
| `F4_H2B_cpsam_noStretch` | F2-L-S23 | `992eb51b…` |
| `F4_H2B_cpdino` / `_noROI_noStretch` / `_noStretch` | same records | `1f617d33…` / `7b63d970…` / `bd937f1b…` |
| `F4_CAAX_cpsam` | 47 CAAX records × 4 stages | `af647727…` |
| `F4_CAAX_cpsam_noROI` | F3-H-S10 (crop correction), F3-L-S14, F3-L-S24 | `bf92eab8…` |
| `F4_CAAX_cpdino` / `_noROI` | same records | `525e4212…` / `ac950c67…` |

- **H2B pins** (Fig 2 cohort): the nucleus-only path.
  - `seg_nuclei_method=3d_flows`, `seg_downsample=2`, anisotropy override 3.09, `seg_nuclei_cellprob_threshold=0`.
  - Flow smoothing z/xy 2/0, `seg_nuclei_min_size=1000`, flow percentiles 1/90.
  - `seg_use_tensorrt=true`, `seg_use_bfloat16=False`, batch 32, `seg_boundary_mode=none`.
  - `seg_model_nuc` is the fine-tuned `H2B_3D_compare_{cpsam,cpdino}` (sha256 `c5a5f0b2…` / `614022…`).
- **CAAX pins** (Fig 3 cohort): two-channel cells.
  - `seg_cell_cellprob_threshold=-6`, smoothing z/xy 2/0, `seg_cell_min_size=2000`, percentiles 1/99.
  - `seg_boundary_mode=expand_cells`.
  - The guiding nucleus model is fine-tuned cpdino (`C:\dev\BFS2_2.30.1_3.13\…\H2B_3D_compare_cpdino`, the same
    sha256 `614022…` as the F2 checkpoint), at cellprob −3, smoothing z 1 / xy 0, min_size 200.
  - The cell models are `CAAX_cell_3D_compare_{cpsam,cpdino}` (sha256 `8ffcbad4…` / `b287c73d…`).
- **Same as Figs 2/3.** The default pins equal the Fig 2/3 pins `F{2,3}_{cpsam,cpdino}_{raw,restored}_cellpose.csv`
  except for `project_root` / GPU keys. The noROI and noStretch variants are the "validated replacement" configs that
  regen_test notes are missing from the Fig 2/3 pins.
- **run_overrides** (recorded in `INDEX_fig4.json`). These are the call arguments outside the CSV, from
  `run_nuclear_benchmark.py` (sha256 `d039905b…`) and `publication_caax_worker.py` (`7b37b7ea…`):
  - The **stage is chosen by `nuclei_input_override` / `cyto_input_override`**. `seg_nuclei_input_source` reads
    "Black Ref + Attenuation + Denoised" in every arm, so a plain `bfs batch` with these CSVs would segment the
    denoised image.
  - The Cellpose models are pre-loaded and compiled with `compile_model_trt` from
    `F:\BFS_final_figures_20260921\engines\` (FP16 `.plan`, all dated 2026-09-21; none newer, so Fig 4 rebuilt no engine).
  - CAAX additionally goes through the `CachedModel` wrapper (`eval(compute_masks=False)` then `_compute_masks`).
  - Masks are re-saved with `compressed_mask`.

  `regen_test/tools/regen.py` (`--wrapper cached`) re-implements these calls for Figs 2/3.

**Where the 800 scored predictions are** (from the `prediction_path` column of `stack_scores.csv`; every file is
listed with sha256 in `data/figure4_ablation_2026-09-23/mask_manifest.csv`):
- br and br_atten:
  - 396 in `F4\jobs\F{2,3}_<model>_<br|br_atten>_<00..40>\runs\…` (H2B `<rec>\nuclei.tif`; CAAX
    `<model>\<rec>\a3.09_p-6_normal\cell.tif`);
  - 4 F3-H-S10 corrections: br in `F4\repairs\F3-H-S10_full_field\R_*`, br_atten in
    `F4\diagnostics\roi_control_F3-H-S10\D_*`.
- raw and restored, all reused from the Fig 2/3 benchmark:
  - 352 in `FF\jobs\…`;
  - 28 in `FF\diagnostics\…`: the validated no-ROI / no-stretch replacements for F2-H-S11, S12, S15, S21, F2-L-S23,
    F3-L-S14 and S24;
  - **16 in `F:\BFS_CAAX_z_smoothing_20260919\{raw,restored}\runs\{cpsam,cpdino}\<rec>\a3.09_p-6_normal_z2_xy0\cell.tif`**,
    for F3-H-S07, F3-H-S22, F3-L-S00 and F3-L-S01. These are the reused tuning-stack cases documented in the Fig 3
    guide (same commit `ef0a2c2`).
  - 4 F3-H-S10 corrections in `F4\repairs\F3-H-S10_full_field\R_*`.

  The first version of this guide said every raw/restored mask was in `FF\jobs`. That was wrong for 48 of the 400.

Commands, as run:

```bash
# WSL, figure repo: fresh destination only
python scripts/prepare_figure4_ablation.py --source /mnt/f/BFS_final_figures_20260921 \
    --destination /mnt/f/BFS_figure4_ablation_20260923
```

```powershell
# Windows: one resumable scheduler per GPU
C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe F:\BFS_figure4_ablation_20260923\run_final_benchmark.py supervise --root F:\BFS_figure4_ablation_20260923
```

F3-H-S10 crop correction. On br_atten, the automatic z ROI took 77–152.5 µm while the reference centroids lay at
9.09–68.44 µm, so both models came out empty. `repairs/F3-H-S10_full_field/registered.json` records
`seg_roi_enable` as the only changed scientific parameter. The steps were:

1. `scripts/prepare_figure4_roi_repair.py --root <study>`.
2. Resume the scheduler, as `launch_roi_repairs.py` did.
3. `scripts/finalize_figure4_roi_repair.py --root <study>`.

### 3. Reference ("ground truth")

The Figure 4 reference is **not a manual annotation**. For every stage and both models, it is the scene's completed
**restored fine-tuned cpdino prediction** from the Fig 2/3 benchmark (the `reference_path` column of
`stack_scores.csv`, one per scene):
- 89 scenes: `FF\jobs\F2_cpdino_restored_*\runs\<rec>\nuclei.tif` (H2B) or
  `FF\jobs\F3_cpdino_restored_*\runs\cpdino\<rec>\a3.09_p-6_normal\cell.tif` (CAAX);
- 7 scenes: the matching `FF\diagnostics\…` replacement (F2-H-S11, S12, S15, S21, F2-L-S23, F3-L-S14, S24);
- 4 scenes: `ZS\restored\runs\cpdino\<rec>\a3.09_p-6_normal_z2_xy0\cell.tif` (F3-H-S07, F3-H-S22, F3-L-S00,
  F3-L-S01; F3-L-S00 is the CAAX example drawn in Fig 4H, the montage and S6).

100 reference files are listed with sha256 in `mask_manifest.csv`, and the per-scene caches are in
`F:\BFS_figure{2,3}_reference_options_20260923\analysis\reference\<rec>\`.

Restored cpdino is therefore a self-comparison (AP 1) in 99 of 100 scenes. In F3-H-S10 the corrected full-field
restored cpdino mask is scored against the unchanged original reference, and its AP50 is 1.0. The scores measure
agreement with a model, not accuracy. Who annotated the fine-tuned models' training labels was not traced here
(not verified).

Eligibility, from `score_matched_benchmark.keep_ids`, applies to reference and prediction alike: an object needs
≥ 2,000 native voxels and an XY bounding box at least 8 px from the image edge. The retained references number
7,743 (F2-H), 4,675 (F2-L), 7,150 (F3-H) and 12,030 (F3-L).

### 4. Scoring (CPU)

```bash
python scripts/score_figure4_ablation.py --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923 --watch --workers 2
# after the 8 F3-H-S10 receipts exist:
python scripts/finalize_figure4_roi_repair.py --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923
python scripts/stage_figure4_ablation.py      --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923   # copies tables/ into data/
```

These write into `--root`. Never run them against the archive; use a copy.

- **AP.** AP = TP/(TP+FP+FN), with one-to-one Hungarian assignment at each IoU threshold
  (`score_matched_benchmark.ap_scores`).
- **E and F.** Best-overlap IoU is the per-reference maximum. E counts references with best IoU < 0.5. F uses only
  references with best IoU ≥ 0.5.
- **Depth.** Depth is `floor(z_um/10)*10+5`.
- **Inputs outside this run.** The scorer reads the endpoint tables and reference caches from
  `/mnt/f/BFS_figure{2,3}_reference_options_20260923`, and the Fig 3 object table from
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/published_run_records/BFS_figure4_audit_20260923/cell_reference_object_volume.csv.gz` (archived 2026-11-17).

`stack_scores.csv` and `ap_per_stack.csv` come out of `scripts/score_figure4_ablation.py::export`:
- the endpoint rows are read from `F:\BFS_figure{2,3}_reference_options_20260923\tables\`;
- the new rows from `analysis/cases/*/complete.json`;
- `apply_registered_repairs` then replaces the 8 F3-H-S10 rows.

`miss_volume_by_depth.csv` is `audit_figure4_current.aggregate_volume` applied to `reference_object_scores.csv.gz`,
which has 252,784 rows, one per retained reference per case.

### 5. Overlay archives (Fig 4 G/H, montage, S6)

`scripts/stage_figure4_overlays.py` builds `data/figure4_overlays/` from the stage images and masks on F:. It
reads only, and writes only to `--output`. For each of the four scenes it:
- takes the native planes and crops from `data/figure2_matched/metadata.json` and
  `data/figure3_matched_review/metadata.json`;
- takes the raw/restored image paths from those files and the br/br_atten paths from `F4\provenance\stage_inputs.json`;
- asserts the sha256 of every image and mask against those records and `stack_scores.csv`;
- applies `keep_ids` to the full 3D labels before slicing;
- checks label counts against `n_reference` / `n_prediction_scored`;
- writes a lossless `.npz` and checks the round trip.

```bash
# from the figures repo checkout (images extra installed); OUT must be a new folder you own
CUDA_VISIBLE_DEVICES="" uv run --frozen python scripts/stage_figure4_overlays.py \
    --root $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923 --output "$OUT"
# or: FIGREPO=<checkout> OUT=<new folder> bash <BFS checkout>/reproducibility/fig4_ablation/verification/tier1/restage_overlays.sh
```

**Re-run here on 2026-10-27: the four `.npz` files and `metadata.json` came out byte-identical to the committed
ones**, and all 54 arrays per scene had equal dtype and values (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/restage_overlays.out`, 183 s,
5 GB peak RSS). Every source hash assertion passed, including the 16 stage images and 20 masks of the four examples.

### 6. Figure build

See tier 1. `uv run bfs-figures publish-figures <names>` promotes the newest build into `figures/`
(`workflows/production/publish_figures.py`; names are matched with `-` read as `_`). Only do this when a change is
intended; it was not run here.

## Expected outputs and numbers

Mean AP@0.5 over 25 scenes, from `stack_scores.csv`. These equal `model_summary.csv` to 1e-16, and were
recomputed again on 2026-10-27 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/a6.out`; `recomputed_ap50_means.csv` byte-identical).

| Cohort | Model | raw | br | br_atten | restored |
|---|---|---|---|---|---|
| H2B high | cpsam | 0.727396 | 0.737695 | 0.812352 | 0.960204 |
| H2B high | cpdino | 0.822927 | 0.808301 | 0.845078 | 1.000000 |
| H2B low | cpsam | 0.170868 | 0.201989 | 0.237385 | 0.949563 |
| H2B low | cpdino | 0.162753 | 0.352928 | 0.385219 | 1.000000 |
| CAAX high | cpsam | 0.897761 | 0.900623 | 0.915521 | 0.972516 |
| CAAX high | cpdino | 0.912864 | 0.911937 | 0.931014 | 1.000000 |
| CAAX low | cpsam | 0.834176 | 0.822205 | 0.830089 | 0.962215 |
| CAAX low | cpdino | 0.859836 | 0.847801 | 0.858402 | 1.000000 |

- **Panel F maximum.** The largest plotted F value is 128.8179% (CAAX low, CPSAM restored, the 125 µm bin,
  54 detections).
- **Restored-CPSAM F range.** By cohort: H2B high 95.37–97.45, H2B low 92.76–101.00, CAAX high 100.64–108.65,
  CAAX low 101.02–128.82.
- **F3-H-S10 correction.** It changed all 8 F3-H-S10 rows of `superseded_stack_scores.csv`. Both br_atten AP50
  values went from 0 to 0.943182 (CPSAM) and 0.960000 (cpdino), and the CAAX-high br_atten means rose by 0.0377 /
  0.0384.
- **Overlay examples.** The per-stage CPSAM AP50 of the four drawn scenes is in the example table above (from
  `metadata.json` `stage_scores`, equal to `stack_scores.csv`). All 16 of those cases were re-scored from the masks
  with identical results (next section).

| Frozen file | sha256 |
|---|---|
| `data/figure4_ablation_2026-09-23/stack_scores.csv` | `12a7ccaec9ec140e…` |
| `…/ap_per_stack.csv` | `94386ca7913cdc61…` |
| `…/miss_volume_by_depth.csv` | `1757869bd8434231…` |
| `…/model_summary.csv` | `078131ecf1ab2435…` |
| `…/coverage.csv` | `cd56e6343b440ecc…` |
| `…/reference_object_scores.csv.gz` | `44bf74b2c28fd3ad…` |
| `data/figure4_overlays/F2-H-S24.npz` / `F2-L-S21.npz` / `F3-H-S00.npz` / `F3-L-S00.npz` | `c638d994…` / `6cf0d9ed…` / `57cc78b6…` / `5a456e23…` |
| `data/figure4_overlays/metadata.json` | `f78a068380694578…` |

## Bit-exact vs tolerance-equal

| Statement | Status | Evidence |
|---|---|---|
| `figure_4.pdf`, `figure_4_montage.pdf`, `supp_figure_6.pdf` rebuild from the committed data | **byte-identical** at PR #8 head (`fa28318d…`, `c13b1418…`, `e8401df4…`), also with every acquisition mount hidden; 0 differing pixels at 150 dpi for Fig 4 | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/run.out`, `hidden_drives.out`, `render_diff_fig4_old_vs_new.out` (re-run 2026-10-27) |
| The three `.svg` files | **not byte-identical** (build timestamp + random ids); **identical after normalising those two** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/run.out` |
| Committed tables == run tables on F: | **byte-identical** (5 CSV + `reference_object_scores.csv.gz`) | `runs_2026-10-27/a6.out`, `a8.out` |
| `model_summary.csv` and `miss_volume_by_depth.csv` from `stack_scores` / `reference_object_scores` | equal to ≤ 1.4e-14, with counts exact | `runs_2026-10-27/a6.out` |
| 801 mask files (800 predictions + the original F3-H-S10 reference) hash as recorded | **all 801 match** `mask_manifest.csv` / `stack_scores.csv` | `runs_2026-10-27/a6.out` |
| Scores re-computed from the archived masks | 31 cases: the 27 of `rescore_sample.csv` (4 shown scenes × 2 models × raw/br/br_atten, 2 F3-H-S10 corrections, F2-H-S21 br) plus the 4 restored-CPSAM cases drawn in the overlays (`rescore_shown_restored.csv`). **Identical TP/FP/FN at all 10 thresholds**, identical object counts; AP floats differ ≤ 1.1e-16 (CSV float round trip) | `runs_2026-10-27/rescore.out`, `rescore_shown_restored.out` |
| Overlay archives from the F: images and masks | **byte-identical** (4 `.npz` + `metadata.json`) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/tier1/restage_overlays.out` |
| Segmentation pins from the 800 job CSVs | **byte-identical** to D: (20) and to `paper_params/` (10 + `INDEX_fig4.json`) | `runs_2026-10-27/pin.out` + comparison in EVIDENCE |
| Fig 4 **masks** regenerated from the images | **never done** for any br/br_atten mask or any CPSAM mask (as of 2026-10-27); the only regenerated masks are the 5 restored-cpdino references in the next row. **Later:** the republish of 2026-10-29/30 regenerated all 800 on main `defadd9e6` with new engines, so not bit-exact by design; those are the masks published now ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)) | regen_test; nothing in the F4 run folder claims a mask regeneration |
| Restored-cpdino reference masks, 5 of 100 | **bitwise** with BFS main b223645cc + the original engines on native Windows (F2-H-S22, F2-H-S23, F2-L-S08, F3-H-S14, F3-L-S03). These are exactly the Fig 4 reference paths. The tested masks are cpdino/restored only. | `D:\BFS_tracking_figure\regen_test\REPORT.md` (no longer on the workstation, 2026-11-12) |
| Stage input images | 8 of the 300 br/br_atten inputs re-hashed (match `stage_inputs.json`), plus the 16 images of the four overlay examples during the re-stage; the rest are not re-hashed | `runs_2026-10-27/a7.out`, `restage_overlays.out` |
| Stage images regenerated from the ND2 files | **never done**; run-level parameters are now pinned (step 1) | — |

## Runtime and resources

| Step | Value | Source |
|---|---|---|
| 400 new br/br_atten cases | 15.78 GPU-slot hours in total, 12.76 h wall (2026-09-23 17:07 to 09-24 05:53, 2 GPUs, 1 slot each, including the 8 corrections) | `result.json` `seconds`/`started` of every case (`runs_2026-10-27/a8.out`) |
| Median per case | H2B 47–71 s; CAAX 120–213 s (br_atten is slowest) | same |
| Preprocessing | F2-L 10 min 42 s (one run, 25 scenes); F3-L 25 min 34 s + 31 min 35 s (two runs); F3-H 25 one-scene runs between 15:41:55 and 16:28:12 (7.4–18.4 min each, median 14.3; at most 8 concurrent); F2-H raw 18 min 46 s and restored 10 min 21 s, br/br_atten not recorded | run logs and provenance JSONs (`INDEX_preprocessing.json`) |
| Figure build (tier 1) | 30–36 s per figure on the first build, ≤ 0.53 GB RSS; 21–63 s per figure in two later `run.sh` runs | measured here |
| Overlay re-stage | 183 s, 5.0 GB peak RSS | measured here |
| Rescoring sample (27 cases) | 227 s on CPU | measured here |

## Run it yourself: GUI and headless

How to run each BFS stage behind Figure 4, the montage and S6 with the GUI or `bfs batch` on BFS main `df2b8ce56`
(v2.39.0, current main on 2026-10-31). The commands are unchanged on `1f79d49aa`; its checks are in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12). The route status below says which ran on a GPU and which were checked on the CPU only. Every
CSV and file list was checked with `bfs tune analyze` (CPU), on main `f30b1d277` on 2026-10-27
(`verification/run_it_yourself/check.sh` → `check.out`) and again on `df2b8ce56` on 2026-10-31
(`check_df2b8ce56.out`, the same findings). Every pinned file was compared with its source. The helper scripts are the Figure 2 guide's
([`../fig2_h2b/verification/run_it_yourself/`](../fig2_h2b/verification/run_it_yourself/)); the reasons for each
rule (why the CSV is copied, how the GUI treats `project_root`, parity evidence) are given in the
[Figure 2 guide](../fig2_h2b/README.md#run-it-yourself-gui-and-headless).

| BFS stage | How the published data was made | Parameter CSV (`paper_params/`) | File list (`paper_params/file_lists/`) |
|---|---|---|---|
| Preprocessing, 4 cohorts (the stage images) | Earlier BFS runs in each source project: F2-H three GUI runs (build unrecorded), F2-L one GUI run (2.22.3), F3-H 25 headless runs (2.30.1), F3-L two GUI runs (2.8.0); step 1 | the 7 pins in `preprocessing/` (step 1 table) | `F2-H_file_list_20260325_181524.csv`, `F2-L_file_list_20260624_163324.csv`, `F3-H_file_list_20260325_181524_cloud_nd2path.csv`, `F3-L_file_list_20260419_055854.csv` |
| Segmentation, br and br_atten arms (the 396 + 4 new masks) | **Not `bfs batch` and not the GUI.** `run_final_benchmark.py supervise` with the Figure 2/3 workers from ef0a2c2: stage image passed as `nuclei_input_override` (and `cyto_input_override` for CAAX), engines from `F:\BFS_final_figures_20260921\engines`, the `CachedModel` split for CAAX. The commands as run are in step 2 | the 10 `F4_*_cellpose.csv` pins | the cohort's list |
| Segmentation, raw and restored arms | Reused from Figures 2 and 3 | see the [Figure 2](../fig2_h2b/README.md#run-it-yourself-gui-and-headless) and [Figure 3](../fig3_caax/README.md#run-it-yourself-gui-and-headless) guides; the default F4 pins equal their pins apart from `project_root`/GPU (step 2) | the cohort's list |

- **The stage is a CSV value in `bfs batch` and the GUI.** Every pin names `Black Ref + Attenuation + Denoised`,
  because the worker chose the stage by override. Set the input source of each arm as below: only
  `seg_nuclei_input_source` for the H2B pins, both it and `seg_cell_input_source` for the CAAX pins (the worker gave
  both channels from the same stage).

  | Arm | Input source label | Folder it reads (`bfs2/cli.py` `_source_to_folder`, plus `_Crop`) |
  |---|---|---|
  | raw | `Raw (no preprocessing)` | `preprocessed/Raw_Crop` |
  | br | `Black Ref Subtracted` | `preprocessed/BROffsetCorrected_Crop` |
  | br_atten | `Black Ref + Attenuation Corrected` | `preprocessed/BROffsetCorrected_AttenuationCorrected_Crop` |
  | restored | `Black Ref + Attenuation + Denoised` (the pin as it is) | `preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop` |

- **Per-record pins.** `_noROI_noStretch` (H2B: F2-H S11, S12, S15, S21), `_noStretch` (H2B: F2-L S23) and `_noROI`
  (CAAX: F3-H S10, F3-L S14, S24) apply to those scenes only; select them with `select_scenes.py`.
- **Not reproduced by `bfs batch`.** The original engines, the `CachedModel` split and the publication code path.
  Main builds TensorRT 11 engines and changed the ROI step (#825, #829). Bit-identical masks are not expected, and
  no Figure 4 mask was ever regenerated (see "Bit-exact vs tolerance-equal"). That held when this was written
  (2026-10-27). The republish of 2026-10-29/30 regenerated them with the job runner, not with `bfs batch`.
- **Machine-specific rows.** Checkpoint paths (`seg_model_nuc`, `seg_model_cyto`) and the Cellpose 3 environment are
  Windows paths; change them, or set `cp3_python`, on another machine.

### Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31

This is the record of 2026-10-31. For `1f79d49aa`, see
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Preprocessing, 4 cohorts | CPU-checked only (the CSVs: `bfs tune analyze` on `df2b8ce56`, 2026-10-31; no GUI session) | F2-L and F3-L executed on GPU (2026-11-01; Figure 2 and 3 guides). F2-H, F3-H: CPU-checked only | F2-L and F3-L executed on GPU (2026-11-01; Figure 2 and 3 guides). F2-H, F3-H: not run |
| Segmentation, br and br_atten arms | CPU-checked only (the converted CSVs) | CPU-checked only (`four_columns.py` copies of all 10 pins as all four arms, through `bfs batch`'s migration and `tune analyze` on `df2b8ce56`; not run) | **executed on GPU** (2026-10-31/11-01, image of `df2b8ce56`, one arm: `fig4_F3L_cpsam_br_atten` with a `four_columns.py` copy, then F3-L-S14/S24 with `seg_roi_enable=false`). Against the job runner's masks on the same commit, 23 stacks: 11,331 of 11,336 cells matched, Dice ≥ 0.99959; S14/S24 604 of 605 cells ([record](../regen_main/beaker/README.md)) |
| Segmentation, raw and restored arms | see the Figure 2 and 3 guides | see Figures 2 and 3 | see Figures 2 and 3 |

- **What ran on GPU: the job runner, not these routes.** All 404 masks that only Figure 4 uses were regenerated
  on GPU on 2026-10-29/30 on main `defadd9e6`, as the published Figure 2/3 workers ran them, with TensorRT 11.4
  engines. 800 of 800 cases were then scored (`republish_v5\fig4\`). Nothing that makes a mask changed between
  `defadd9e6` and `df2b8ce56`. One line, as `jobs\fig4.jobs` ran it:

  ```bash
  bash $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig4/bin/run_line.sh fig4_F3_cpsam_br_00
  # -> republish_worker.py with /home/derekt/envs/bfs2-t114 in /home/derekt/bfs_wt/main_v5 (defadd9e6, asserted clean)
  ```

  - The v5 harness, including the assembly, the staging and the diagnosed-empty-prediction registry, is archived in
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/republish_v5/` with its `fig4.jobs`.
  - The results are in [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run).
- **Rows main needs** (on `df2b8ce56`, and still on `1f79d49aa`). The pins carry `seg_tile_grid=cellpose`; the
  registry default is `anchored`. They also need `seg_roi_extend_dim_edges=False` (default True): without it, #825
  grows the ROI on 48 of the masks only Figure 4 uses.
- **The pins are two-column CSVs.** `bfs batch` refuses them as they are, so the commands below convert them with
  `four_columns.py`. Why, and its check, are in the [Figure 2 guide](../fig2_h2b/README.md#headless-bfs-batch).
- **The Beaker image.** The runs recorded here used the image of main `df2b8ce56`
  (`derekt/bfs2-gpu-main-df2b8ce56`), which includes #864; the first image, main `568fced4e`, predates it. Since
  then `beaker_run.py` defaults to `--image latest`, the newest release's image. On 2026-11-12 that is v2.41.0,
  whose `bfs2/` equals `1f79d49aa`, and `plan` stops if Beaker does not hold that image yet. The regeneration queue
  pins `derekt/bfs2-gpu-v2-40-0`, which runs main's segmentation code.
- **Raw inputs.** Every ND2 and black reference of the four cohorts is an FMS file with a public S3 copy; the URLs
  are in the Figure 2 and 3 guides (Raw inputs) and in [`../DATASETS.md`](../DATASETS.md). None needs `\\allen`.
- **The preprocessing pins on main do not reproduce the published z-attenuation**; the `*_main.csv` pins in
  [`../regen_main/preprocessing/pins/`](../regen_main/preprocessing/pins/) set the rows main added back. The Figure 3
  guide says what was measured.

### Headless (`bfs batch`)

```bash
cd <BFS checkout>
python -c "import bfs2; print(bfs2.__file__)"        # must print a path inside this checkout
G=$PWD/reproducibility/fig4_ablation; T=$PWD/reproducibility/fig2_h2b/verification/run_it_yourself; PP=$G/paper_params
P=<new project folder>; mkdir -p "$P/configs" "$P/preprocessed"

# Stage images: run the cohort's preprocessing pins as in the Figure 2 / Figure 3 guides, or link the archived
# folder of the arm (it is only read). Example: CPSAM on the br_atten stage of F3-L (CAAX, low power).
ln -s "$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed/BROffsetCorrected_AttenuationCorrected_Crop" \
    "$P/preprocessed/BROffsetCorrected_AttenuationCorrected_Crop"
python -I $T/four_columns.py $PP/F4_CAAX_cpsam_cellpose.csv "$P/configs/processing_parameters.csv" project_root="$P" \
    "seg_nuclei_input_source=Black Ref + Attenuation Corrected" "seg_cell_input_source=Black Ref + Attenuation Corrected" \
    seg_roi_extend_dim_edges=False
python -m bfs2.cli batch "$P/configs/processing_parameters.csv" $PP/file_lists/F3-L_file_list_20260419_055854.csv \
    --stages segment --output-dir "$P"
# -> $P/segmented/BROffsetCorrected_AttenuationCorrected_Crop_3d_flows/<scene>/
# H2B pins: set only seg_nuclei_input_source, and use the F2-H or F2-L list.
# F3-L S14/S24: select_scenes.py <F3-L list> <new list> 14,24 with F4_CAAX_cpsam_noROI_cellpose.csv (F3-H S10: the F3-H list, scene 10).
```

### GUI

Follow the GUI steps of the [Figure 2 guide](../fig2_h2b/README.md#gui) with a `four_columns.py` copy of a pin from
this folder and the cohort's file list. On the **Segment** page set the input source(s) to the arm's label from the table above:
**Segmentation Input Source** for the H2B pins, **Nuclei Input Source** and **Cell Input Source** for the CAAX pins.

### Beaker

The same CSVs and file lists as the headless route, run by `bfs batch` inside a BFS image through
[`../common/beaker_run.py`](../common/BEAKER.md). The recorded runs used the image of BFS main `df2b8ce56`
(`derekt/bfs2-gpu-main-df2b8ce56`). `beaker_run.py` now defaults to `--image latest` (2026-11-12: v2.41.0, the
`bfs2/` of `1f79d49aa`); add `--image derekt/bfs2-gpu-main-df2b8ce56` to `plan` to repeat the recorded run.
`plan` is a dry run. `run`, `status`, `fetch` and `clean` follow it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).
The commands below ran on 2026-10-31/11-01 (workloads `01M69EWNZQ1P11C769DW8CWKMJ`, 227 min, and
`01M6BQHN24HNW0XWJ51KKB717V` for S14/S24, 21 min, on an L40S). Against the job runner's masks on the same commit,
23 stacks: cells 11,336 against 11,334 with 11,331 matched and Dice ≥ 0.99959, nuclei 10,809 of 10,834 matched;
S14/S24 with the ROI off: cells 604 of 605 and nuclei 556/556 matched. The 25-stack run alone gives S14 with the ROI
on, which comes back empty. Exact commands and comparisons:
`../regen_main/beaker/fig4_F3L_cpsam_br_atten/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig4_F3L_cpsam_br_atten/commands.sh`),
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s14_s24_roi_off/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s14_s24_roi_off/commands.sh`).

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/fig4_ablation/paper_params
T=reproducibility/fig2_h2b/verification/run_it_yourself
P313="$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed"
# bfs batch refuses the two-column pin, so convert it first, from a BFS main checkout (it supplies Stage/Description;
# on 1f79d49aa the copy equals the recorded one in Parameter, Value and Stage: $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/main_1f79d49aa/four_columns_arms.out):
python -I $T/four_columns.py $PP/F4_CAAX_cpsam_cellpose.csv <work>/F4_CAAX_cpsam_cellpose_4col.csv \
    seg_roi_extend_dim_edges=False
# CPSAM on the br_atten stage of F3-L, from the archived stage images (21 GB uploaded):
$B plan <stage>/fig4_F3L_cpsam_br_atten --run fig4_F3L_cpsam_br_atten --stages segment --allow-local \
    --params <work>/F4_CAAX_cpsam_cellpose_4col.csv --filelist $PP/file_lists/F3-L_file_list_20260419_055854.csv \
    --project-dir "$P313/BROffsetCorrected_AttenuationCorrected_Crop=preprocessed/BROffsetCorrected_AttenuationCorrected_Crop" \
    --set "seg_nuclei_input_source=Black Ref + Attenuation Corrected" \
    --set "seg_cell_input_source=Black Ref + Attenuation Corrected" \
    --set seg_model_nuc=/app/models/segmentation_models/nuclei/H2B_3D_compare_cpdino --upload-row seg_model_cyto \
    --set br_path= --set bead_path= --set cls_model_file=
$B run <stage>/fig4_F3L_cpsam_br_atten
# F3-L-S14 and S24: as in the Figure 3 guide's Beaker route, with this arm's inputs and --set seg_roi_enable=false.
```

The models are handled as in the Figure 3 guide's Beaker route. The other pins use the same command with the input
source and list the headless route names.

### Validation (2026-10-27, repeated on `df2b8ce56` 2026-10-31)

On 2026-10-31 the same script against a clean checkout of `df2b8ce56` with `/home/derekt/envs/bfs2-t114/bin/python`
gave the same findings (`check_df2b8ce56.out`; only timestamps and paths differ). The `four_columns.py` copies are
checked in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/four_columns_check_df2b8ce56.out`.

**Step 1 of `check.sh` changed on 2026-11-12.** Its sources for the 10 segmentation pins were on
`D:\BFS_tracking_figure`, which is gone. It now compares those pins with the published job CSVs on F:
(`pins_vs_job_csvs.py`) and the other 11 files as before. Both recorded outputs above ran the earlier step 1.
On `1f79d49aa` only step 1 was repeated (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/main_1f79d49aa/pins_vs_job_csvs.out` and
`pin_sources_present.out`). The 87 `tune analyze` runs were not: they call `python -m bfs2.cli`, and nothing of
that kind runs while the S10 benchmark does. The static checks in the status section stand in for them.

`BFS=<BFS checkout> PY=<its python> WORK=<new folder> bash verification/run_it_yourself/check.sh`, run from this folder with the BFS main checkout and `~/miniforge3/envs/bfs2-trt11/bin/python` (`check.out`, 426 s, exit 0):

- 21/21 pinned files equal their sources (10 segmentation pins, 7 preprocessing pins, 4 file lists).
- The F2-H, F2-L and F3-L lists' crop boxes reproduce all 25 stage shapes of their cohorts. The F3-H list has no
  crop boxes (its runs cropped automatically), and every cohort's four stage images have one shape per scene.
- **87 `tune analyze` runs, 0 errors**: the 7 preprocessing pins against their cohort's list, and each of the 10
  segmentation pins as all four arms against both lists of its compartment. The 17 runs against the F3-H list read
  the ND2's metadata over S3 and reported `[OK] No issues found`; the others report only the INFO line for the
  `\\allen` ND2, which is not reachable here.

## Gaps

- **Code not on main.** This holds for the PR #8 files. The files published now were segmented on main
  `defadd9e6` (2026-10-29/30; [status](#status-on-bfs-main-1f79d49aa-2026-11-12)). The inference code (ef0a2c2) is not on main. It is public as the head of branch
  `archive/fig2-4-ef0a2c2b` on GitHub (pushed 2026-10-27); the clone `C:\dev\BFS_gui_workstation_handoff\BFS`,
  of which the checkout that ran it (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS`) is a worktree, also has it.
  `INDEX_fig4.json`'s `bfs2_source` text ("not contained in origin/main or any remote-tracking ref of that clone")
  describes that clone's refs and is kept byte-identical to the index on D:.
  regen_test showed main b223645cc reproduces Fig 2/3 cpdino-restored masks bitwise, but only with the original engines
  and the publication call path.
- **Preprocessing builds.** F3-L ran BFS 2.8.0 and F3-H ran 2.30.1, both with no git commit recorded. The build
  that made the F2-H images is not recorded at all.
  - F2-H br/br_atten is tied to its run only by time.
  - F3-H has no exact snapshot; use its run logs (paths in `INDEX_preprocessing.json`) for the full parameter block.
- **Nothing upstream of the masks was regenerated.** No stage image has been regenerated from the ND2, and no Fig 4
  br/br_atten or CPSAM mask has been regenerated for a bit-exactness test. This was the state on 2026-10-27; on
  2026-11-12 it still holds for the stage images. The masks were regenerated on main later, with new engines, so
  not bit-exact.
- **No GPU run on `1f79d49aa`, and no plain `bfs batch` run feeds the figure yet.** Both are open, in
  [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).
- **Reference is not human truth.** It is model-derived (restored cpdino). The 0.743 line comes from a different 2D
  dataset.
- **Classifier companion not covered.** The historical classifier-audit companion (shared masks, restored-trained
  random forest) is a separate artifact and is not covered here.
