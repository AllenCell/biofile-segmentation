# Figures S12, S13 and S14: the Data Viewer, the depth-attenuation fits and capacity at a glance

These three supplements were added to the figures repository in bfs-paper-figures PR #34 (2026-11-13), after the
other guides' status sections were written. None of them needs a BFS run of its own: S12 shows the Data Viewer on
Figure 5's tracks, S13 plots fits that the Figure 2–4 preprocessing saved, and S14 summarises the S8 and S9 runs.
This guide gives their data sources and commands. Tier 1 is checked by the figures repository's own build of every
display item at `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd` (the published files are unchanged at `FIGREPO_COMMIT`); tiers 2 and 3 below have not been run for these items.

**Setup.** The figures repository is [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures)
at `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18` (`FIGREPO_COMMIT`), cloned and synced as [QUICKSTART.md](../QUICKSTART.md#the-two-repositories)
shows. Archived inputs are under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
`\\allen\aics\bfs\BFS_paper_2026`; [the archive](../QUICKSTART.md#the-vast-archive)).

| Item | Tier 1: committed tables (CPU) | Tier 2: processed outputs on VAST | Tier 3: full reprocessing |
|---|---|---|---|
| Figure S12 | `bfs-figures supp-figure-12`, 8 s | No stager. Re-capture the screenshots from the committed tracks (below); BFS `1f79d49aa` and Playwright | Figure 5's tracking run ([Figure 5 guide](../fig5_lattice/README.md)) |
| Figure S13 | `bfs-figures supp-figure-13`, 10 s | Panels A and B only, from scene S21's saved fit on VAST; C and D have no archived source (below) | The Figure 2 and 3 preprocessing from the ND2s |
| Figure S14 | `bfs-figures supp-figure-14`, 6 s | As S8 and S9: the `supp_figure_8` stager and `scripts/stage_fresh_queue_tracking.py` (below) | As S8 and S9 ([performance guide](../performance/README.md)) |

All tier-1 commands run in `$FIGREPO` as `uv run --frozen --extra images bfs-figures <target>` and write
`results/<date>/<item>/`. The times are one build on the workstation (2026-11-16).

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/supp_figure_12.pdf` = `.ai` | `6163683be4ae39dd61b8e06753251f2edc581c1c6702ce160907e5c45c2f799c` |
| `figures/supp_figure_12_page1.pdf` | `76daea8a19550cbda2e2942a7c00758225b1c6254118418f9b9b7cdcc50ca233` |
| `figures/supp_figure_12_page2.pdf` | `ef20ce360f3324cfb5f7726d8b5db7de55b12e4f1b70f9dfc7030d9d92188393` |
| `figures/supp_figure_13.pdf` = `.ai` | `4aa188ee435bd3b55f8aa405272ae7c688f411d9f36186be451d16916a131a3e` |
| `figures/supp_figure_14.pdf` = `.ai` | `a46c604da65515771d41e04a96f2349d268972f45379f6c36a151c66b75164fe` |

## Figure S12: the Data Viewer

**What it shows.** Crops of BFS2's Data Viewer (BFS 2.41.0, `1f79d49aa`) running unmodified on the tracks of the
plotted Figure 5 run: 38,143 objects in 374 tracks, T100–T299.

**Data, in the figures repository.**

- `data/data_viewer_screenshots_2026-11-12/`: the crops `A1.png`, `A2.png`, `B.png`, `C.png`, `D.png`, `E.png` and
  `receipt.json`, which records the BFS2 commit, the browser and package versions, every action in the window,
  every value read from the page and, per crop, its frame, box, sha256 and smallest type.
- `data/lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz`: the tracker's own
  `tracking_data.json` of that run, from which the viewer project is laid out.

**The run behind the tracks.** Case `T3_1_rejoin_fix_main` of the 2026-11-11 rerun on BFS main `1f79d49aa`. Its
records are in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5`,
and its masks and tracks are byte-identical in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3`.

**Tier 2: re-capture.** From `$FIGREPO`, with a viewer environment that holds BFS2's Data Viewer dependencies and
Playwright (the package list is in `scripts/capture_data_viewer.py`'s docstring) and a BFS checkout at `1f79d49aa`
on `PYTHONPATH`:

```bash
uv run python scripts/build_data_viewer_project.py <scratch>/project          # writes project_receipt.json
<viewer env>/bin/python scripts/capture_data_viewer.py --bfs <BFS checkout at 1f79d49aa> \
    --project <scratch>/project --out <new folder> --date <YYYY-MM-DD>
uv run --frozen pytest tests/test_supp_figure_12.py                          # recomputes every on-screen value
```

Write `--out` to a new folder and compare its `receipt.json` with the committed one. Pixels will differ with the
browser build and fonts; the values the receipt reads from the page should not. The paired napari window is not
shown in the figure, because the image volumes were not on the capture workstation.

## Figure S13: depth-attenuation fits

**What it shows.** The exponential that BFS2 fitted per scene and channel during depth-attenuation correction. A and
B: one low-irradiance scene (3500008568 S21, the Figure 1B volume), with the fitted statistic re-measured from the
released volumes. C and D: the saved fits of all 50 Nikon benchmark scenes (25 high, 25 low irradiance) per channel,
100 fits.

**Data, in the figures repository.**

- `data/workstation_audit/attenuation_fits.csv`: the 100 saved fits, one row per scene and channel, written by
  `scripts/reconcile_workstation.py` from each scene's `QC_Diagnostics/z_fit_params.csv` (column meanings in
  `src/bfs_figures/manifests/attenuation_fits.yaml`).
- `data/platform_examples/restoration_{,caax_}blackref_volume.npz` and `restoration_{,caax_}depth_volume.npz`: scene
  S21 before and after correction, every second plane and pixel. Panels A and B measure these.

**Tier 2.** The saved fit of scene S21 is on VAST:
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/single_tp_3500008568_20260501_25_5/preprocessed/BROffsetCorrected_AttenuationCorrected_Crop/3500008568_20260501_25_5_S21/QC_Diagnostics/z_fit_params.csv`.
Its two rows give the same values as that scene's two rows of `attenuation_fits.csv` (checked 2026-11-16, to the
last printed digit), so panels A and B can be checked against an archived source. **The other 49 scenes' `z_fit_params.csv` were not archived**: the preprocessed stacks of both
acquisitions are on VAST (`…/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/Project_3.13_single tp_25%_488_40.6%_640`
and `…/inputs/single_tp_3500008568_20260501_25_5`), but their `QC_Diagnostics/` folders are not. Panels C and D
therefore rest on the committed table. `scripts/reconcile_workstation.py --drive <mount>` re-derives the whole table
only from a drive that holds both projects' `preprocessed/BROffsetCorrected_AttenuationCorrected_Crop/*/QC_Diagnostics/`.

**Tier 3.** Preprocessing the two Nikon acquisitions from their ND2s (the F2-H and F2-L preprocessing of the
[Figure 2 guide](../fig2_h2b/README.md), or Beaker `fig2_F2L_pre` and `fig1_panel_b`) writes a new
`z_fit_params.csv` per scene. On BFS main the original pins gain #900's z-attenuation rows; use
`../regen_main/preprocessing/pins/*_main.csv` for the published z-attenuation.

## Figure S14: capacity at a glance

**What it shows.** A: the largest segmentation input each configuration completed (in-memory baseline, streamed
execution under WSL and native Windows, one H200 job at 1.06 teravoxels). B: tracked nuclei per frame that BFS2 and
HOCT completed on the synthetic ladder.

**Data, in the figures repository** (manifest `src/bfs_figures/manifests/capacity_scaling.yaml`):
`data/performance_scaling_2026-10-05`, `data/segmentation_scaling_2026-10-06_corrected`,
`data/segmentation_scaling_2026-10-06_windows`, `data/segmentation_scaling_2026-10-08_windows`,
`data/segmentation_scaling_2026-10-29_beaker` and `data/tracking_fresh_2026-10-24`. S8, S9 and Table S4 read the
same tables.

**Tier 2.** The harness records are on VAST:
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/BFS_tracking_figure/{scaling2,segscale,segooc,fresh_2026-10-22}`
(the files the figures read), with the full folders in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/`. From `$FIGREPO`:

```bash
uv run --frozen python scripts/stage_fresh_queue_tracking.py      # B: reads CTC_Tracking_Data/BFS_tracking_figure/fresh_2026-10-22 on the mount
uv run --extra images python scripts/stage_from_run.py <run folder> --figure supp_figure_8   # S8 and S9 tables
uv run --frozen pytest tests/test_supp_figure_14.py
```

`stage_fresh_queue_tracking.py` writes into `data/tracking_fresh_2026-10-24/`, so run it in a scratch clone and
compare with the committed folder. The `supp_figure_8` stager needs a run folder whose `handoff.csv` names each
harness folder as a `benchmark` row (its docstring lists them); the [performance guide](../performance/README.md)
gives the CPU checks of the same records (`verification/run_all.sh`).

**Tier 3.** The scaling harnesses of S8 and S9 ([performance guide](../performance/README.md)). By the user's
decision of 2026-11-12 the archived runs are the record and the spot checks stand; the 1.06-Tvox H200 point is the
record for S9 and S14 A.
