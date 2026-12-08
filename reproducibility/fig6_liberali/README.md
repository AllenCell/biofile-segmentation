# Figure 6 (Liberali mouse organoid): from the raw OME-Zarr to the final figure

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/fig6_liberali/` (for example `fig6_manuscript_text.md`, `hash.log`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig6_liberali/`.

Figure 6 is a 2 × 2 comparison on one single-cell-derived mouse organoid (Liberali lab, W1-P11 roi00,
T1–T600, 2 µm planes at 0.26 µm pixels):

|                 | BFS tracking | HOCT tracking |
|---|---|---|
| **denoised z stacks** | `bfs_dn` | `hoct_dn` |
| **raw z stacks**      | `bfs_raw` | `hoct_raw` |

Both inputs are segmented by the **same fine-tuned Cellpose-SAM model** (`liberali_cpsam_v5_epoch_0070`) with
BFS's mitotic mask correction. BFS tracks with the `mouse_organoid_mitotic` profile plus the backward merge
split (`track_merge_split_backward`); HOCT tracks the same images and masks. Panels c to e are scored against
hand annotation: gold masks T12–T262, gold divisions T13–T400, a gold lineage that links them, and the reviewed
T300 founders. Panels f and g use no reference.

All paths below are Windows paths on the analysis workstation; `D:\` is `/mnt/d` and `F:\` is `/mnt/f` in WSL.
`<PROJ>` is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS2_Projects/Project_Liberali_Organoid`.

**Final: v23 (2026-11-11),** v22's analysis on masks segmented on BFS main; see "Update 2026-11-11" below. The
status and table directly below are those of v9, the first final build. v23 was published on 2026-11-12
(bfs-paper-figures #28, merge `b9e05d5`; its text in bfs-paper #19, merged as `2e3bcb9`). What it was built from,
how each route stands on BFS main `1f79d49aa`, and why this guide gives BFS denoised a BC(2) of both 0.73 and 0.79:
[Status on BFS main 1f79d49aa (2026-11-12)](#status-on-bfs-main-1f79d49aa-2026-11-12).

**Status 2026-10-28: done (build v9).** Both arms ran from the raw OME-Zarr on 2026-10-27 and 28, the figure
pipeline built the final figure end to end in about 30 minutes, and bfs-paper-figures publishes it from the frozen
snapshot (Step 5). v9 replaced v8 the same day: it scores the CTC metrics, the founders and the reference tree against
a gold lineage built from the gold masks and gold divisions (56 tracks, all 26 gold
divisions of T12–T262) instead of the curated lineage, and its gold inputs include the T260 repair (Ground truth).
Against the hand annotation:

| Arm | Detection F1, gold masks T12–T262 | TRA / BC(2), gold lineage T12–T262 | Division F1, T13–T272 (found/gold, false) | Division F1, held-out T273–T400 | Founders T262 (gold lineage) / T300 (reviewed) |
|---|---|---|---|---|---|
| BFS denoised | 0.995 | 0.991 / 0.73 | 0.76 (21/27, 7) | 0.76 (14/15, 8) | 23/30 / 20/27 |
| BFS raw | 0.989 | 0.986 / 0.61 | 0.66 (19/27, 12) | 0.59 (13/15, 16) | 13/30 / 13/27 |
| HOCT denoised | 0.992 | 0.986 / 0.51 | 0.67 (19/27, 11) | 0.40 (7/15, 13) | 14/30 / 9/27 |
| HOCT raw | 0.985 | 0.979 / 0.37 | 0.42 (15/27, 30) | 0.32 (6/15, 17) | 16/30 / 12/27 |

`manuscript_text.py` writes the manuscript's Results paragraph, STAR Methods section and legend from the scored
CSVs; its output for this build is `fig6_manuscript_text.md`.

**Update 2026-11-10: tracking fix (BFS2 PR #903, `track_reclaim_lag_frames`).** Panel d's division F1 dipped in
T201–T272 because BFS gave a newborn daughter to a neighbour in dense division clusters (T206, T217–T218, T229):
one real division then scores as a miss plus a false call. BFS already returns a stolen daughter to her mother, but
only when the mother's volume drop falls in the daughter's birth frame, and transient mask merges move it by a
frame here. With `track_reclaim_lag_frames=1` (now in both pinned CSVs, `run/fig6_bfs_*.csv`) the drop may sit one
frame off, volumes are read as 3-frame medians, and a neighbour that kept its own size must stay within 0.8–1.25x of
it. Both BFS arms were re-tracked on their published masks with this setting (segmentation, HOCT and panel g
unchanged) and v9 rebuilt:

| Arm | TRA / BC(2), gold lineage T12–T262 | Division F1, T13–T272 (found/gold, false) | Division F1, T273–T400 | Founders T262 / T300 (reviewed) |
|---|---|---|---|---|
| BFS denoised | 0.991 / 0.73 → **0.991 / 0.79** | 0.76 (21/27, 7) → **0.86 (24/27, 5)** | 0.76 (14/15, 8) → **0.74 (14/15, 9)** | 23/30 / 20/27 → **25/30 / 20/27** |
| BFS raw | 0.986 / 0.61 → **0.986 / 0.65** | 0.66 (19/27, 12) → **0.74 (21/27, 9)** | 0.59 (13/15, 16), unchanged | 13/30 / 13/27 → **17/30 / 14/27** |

The rest of the gold-lineage CTC row for BFS denoised: CT 0.379 → 0.393, TF 0.912 → 0.920, CCA 0.773 → 0.783. Two
figure changes go with it. Panel e marks every gold division an arm missed with a red cross on the arm's track
that holds the gold mother (`03d_gold.py` writes them to `data/gold_division_calls.csv` as kind `missed`), so a
division an arm never called is visible: HOCT denoised misses the green founder's T30 division, because it links
that nucleus to the blue founder. Panel d now says T273–T400 is "held out from fine-tuning": the segmentation
fine-tune never saw it, but the tracking setting above was chosen against the gold divisions of all of T13–T400.

- **What it does not fix.** A one-factor sweep of 20 tracking settings on top of it changed none of BFS denoised's
  last three misses. At T125 and T260 the daughter stays inside a neighbour's mask for 6 and 23 frames, longer than
  a merge split may divide. At T206 the daughter (158 µm³) is under the backward split's piece floor of half the
  frame median (230 µm³). All three are separated in the gold masks, so they are segmentation errors for the next
  fine-tune, not tracking settings.
- **Why v9 scores lower than the Oct 15 provisional figure** (stock Cellpose-SAM, scored against the curated
  lineage T7–T600: BFS denoised CT 0.68, BC(2) 0.87, CCA 0.96). The curated lineage was made by hand-correcting the
  stock BFS denoised tracking, so that arm was largely scored against its own output, and the lineage itself gets
  only 13 of the 27 reviewed T300 founders right. Scored against the gold annotation with the v9 scorer, the stock
  arms are worse than the fine-tuned ones on every metric, in all four arms:

| Gold, T12–T262 / T13–T400 | BFS denoised stock → fine-tuned | BFS raw stock → fine-tuned | HOCT denoised stock → fine-tuned | HOCT raw stock → fine-tuned |
|---|---|---|---|---|
| CT | 0.16 → 0.38 | 0.15 → 0.23 | 0.00 → 0.20 | 0.00 → 0.18 |
| BC(2) | 0.58 → 0.73 | 0.33 → 0.61 | 0.34 → 0.51 | 0.18 → 0.37 |
| CCA | 0.33 → 0.77 | 0.22 → 0.56 | 0.32 → 0.71 | 0.17 → 0.29 |
| Division F1, T13–T272 | 0.57 → 0.76 | 0.42 → 0.66 | 0.48 → 0.67 | 0.22 → 0.42 |
| Division F1, T273–T400 | 0.36 → 0.76 | 0.35 → 0.59 | 0.14 → 0.40 | 0.21 → 0.32 |
| Founders right, T262 | 30% → 77% | 0% → 43% | 27% → 47% | 0% → 53% |

  (Fine-tuned values are v9 before the tracking fix. The stock arms are `<PROJ>/sweeps/ablation/{bfs_dn_mouse,
  bfs_raw_mouse,hoct_dn,hoct_raw}`, scored by a copy of `figure_pipeline/` with `ARM_RUN` pointed at them.)
- **Rerunning it.** The `track_reclaim_lag_frames` row needs a BFS with #903 (on main from f75a19f2c). The
  published runs were tracked on its branch at e003064fc; the merge adds only a clamp for a negative lag, which
  does not touch a lag of 1. A BFS without #903 does not read the row, so it tracks as the v9 arms
  above (`expected/ft_tracked_bfs_{dn,raw}.sha256`); with #903 the tracked outputs are
  `expected/ft_tracked_bfs_{dn,raw}_lag1.sha256`.
- **WSL on the analysis workstation (2026-11-10).** The Windows NVIDIA driver was updated (616.92, 2026-10-29) under
  a running WSL session, and on 2026-11-10 an unattended-upgrades `ldconfig` created
  `/usr/lib/wsl/lib/libnvidia-gpucomp.so.615.71.08`. From then on every CUDA runtime start in WSL deadlocked loading
  it, while the driver API still worked. `wsl --shutdown` clears it. Without a restart, put an empty file with that
  name first on `LD_LIBRARY_PATH` for the job, which makes that load fail as it did before. Tracking here ran on the
  CPU, so it never hit this.

**Update 2026-11-11: v23, the masks of BFS main.** v22 (above) re-tracked the masks made at `172e3ef74` with a
TensorRT v4 plan of the fine-tuned model. A v4 export takes the loaded net (bf16 when `seg_use_bfloat16=True`, as in
these CSVs) and runs GELU in fp16. #864 (on main from `defadd9e6`) exports every engine from the fp32 checkpoint and keeps norms,
softmax and GELU in fp32. v23 is v22's analysis on masks made that way, and is the published figure:

- **Segmentation.** The published preprocessed images were segmented again on main `df2b8ce56` (v2.39.0, TensorRT
  11.4) with the arms' own CSVs and the same model, in 8 `bfs batch --stages segment` runs per arm. Each run copied
  its inputs and refused any whose sha256 differs from `expected/ft_{raw,denoised}_crop_T0001-0600.sha256`.
  Denoising was not rerun: #864 changes nothing in the Cellpose 3 graph (BatchNorm and ReLU, fp32 weights). Against
  the published masks: foreground Dice 0.9994 (raw) and 0.9993 (denoised); objects of at least 100 µm³
  25,530 → 25,533 and 25,459 → 25,455; the count changes on 22 and 24 of 600 frames; no ROI box changes
  ([`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-6--s11-the-organoid-figure)).
- **Tracking.** BFS ran on main `f75a19f2c` (the #903 merge) with v22's `track_reclaim_lag_frames=1`, on the CPU as
  v22 was; every `track_*` row of the CSV equals v22's. HOCT ran on the same masks.
- **Control.** On the published masks, the same code and settings reproduce v22's tracking exactly, both on the CPU
  and with a GPU visible: tracks, `object_id_to_track_id.csv` and 600/600 tracked masks, in both arms. So every
  change below comes from the masks, and on these runs the CPU-only matcher path gives the GPU path's tracks.

| Arm | TRA / BC(2), gold lineage T12–T262 | Division F1, T13–T272 (found/gold, false) | Division F1, T273–T400 | Founders T262 / T300 (reviewed) |
|---|---|---|---|---|
| BFS denoised | 0.991 / 0.79, unchanged | 0.86 (24/27, 5), unchanged | 0.74 (14/15, 9) → **0.72 (14/15, 10)** | 25/30 / 20/27, unchanged |
| BFS raw | 0.986 / 0.65 → **0.985 / 0.63** | 0.74 (21/27, 9) → **0.68 (20/27, 12)** | 0.59 (13/15, 16) → **0.60 (13/15, 15)** | 17/30 / 14/27 → **11/30 / 10/27** |
| HOCT denoised | 0.986 / 0.51 → **0.986 / 0.54** | 0.67 (19/27, 11), unchanged | 0.40 (7/15, 13) → **0.39 (7/15, 14)** | 14/30 / 9/27 → **10/30 / 9/27** |
| HOCT raw | 0.979 / 0.37 → **0.979 / 0.38** | 0.42 (15/27, 30) → **0.43 (15/27, 28)** | 0.32 (6/15, 17) → **0.35 (7/15, 18)** | 16/30 / 12/27 → **10/30 / 8/27** |

Detection F1 against the gold masks is unchanged in every arm. Of the other gold-lineage CTC scores, CCA moves most:
BFS raw 0.667 → 0.500, HOCT denoised 0.708 → 0.760. BFS on denoised input still leads every CTC metric. One paragraph
of the Results text changes (`fig6_manuscript_text.md` is now v23's). On 2026-11-12 it was regenerated so that its
Methods name v23's commits.

- **Where it is.** All four arms: `<PROJ>\sweeps\finetune\regen_main_lag1`. Masks, tracking and HOCT are copied
  there; the preprocessed images are linked to `regen`; each arm has `segmentation_receipts/` and a `README.txt`.
  Build: `<PROJ>\figure_preprocessing_ablation\v9_main_lag1`. Its `config.py` points every arm at
  `regen_main_lag1` and its `11_revision_deliverables.py` names the three commits; the rest is v22's code. The
  PDF is also at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/fig6/figure_6_11_11_final_v23.pdf` (sha256 `04b07bd1…`, = the build's `figure/fig.pdf`).
  `regen_lag1`, `v9_lag1` and `figure_6_11_10_final_v22.pdf` are kept as v22's record.
- **Expected hashes.**
  - Masks before and after tracking: `expected/ft_masks_{raw,denoised}_main_T0001-0600.sha256`.
  - BFS tracking: `expected/ft_tracked_bfs_{dn,raw}_main_lag1.sha256`.
  - HOCT: `expected/ft_hoct_{dn,raw}_main_RES.sha256`.
  - The hashing run: `hash_main.log`.
- **Rerunning it.** Steps 1–3 on BFS main from `f75a19f2c` use v23's settings, since the pinned CSVs carry the #903
  row. They also rerun the denoising, and a freshly built TensorRT plan of the denoise net can change the denoised
  images slightly, so compare such a rerun's scores, not its bytes (not tested). To reproduce v23's bytes, segment
  the published preprocessed images as above; the runners are archived under `../regen_main/` (`s11/`,
  `s11_lag1/`).

**Update 2026-12-05: the stock-model tracking runs need the tracker of October 2026; the figure does not.**
Checked on BFS main `8a67368df`:

- **The published figure is not affected.** Re-tracking v23's masks on main gives v23's tracking in both BFS arms
  ([What reproduces exactly](#what-reproduces-exactly)).
- **Seven older tracking runs no longer reproduce byte for byte on main.** They are `B4_bfs_T1_600`,
  `B7_bfs_T1_600_override_resolved`, `H4_minv100`, `B2_bfs_mitotic_group` and `M5_mitofix` (the runs behind the
  curated lineage) and `bfs_dn_mouse` and `bfs_raw_mouse` (the stock-model arms). None of them is one of the
  figure's four arms; the figure pipeline and the curation chain read their recorded outputs. Those outputs,
  `expected/tracked_*.sha256`, are the output of BFS main from `d41ef7154` to `a16db1a7d`. From #848
  (`60d807851`, first released in v2.38.0) an intended tracker fix gives the runs slightly different tracks, and
  BFS refuses B7's lineage override. Scores against the gold references move by one event or a few nuclei, in
  both directions.
- **What to do.** Use the archived runs, or re-make them on a commit in that range. On a newer BFS compare
  scores, not bytes. The commits, the measured differences and the override:
  [The stock-model tracking runs](#the-stock-model-tracking-runs-which-bfs-re-makes-them).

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
| Figure 6 | `bfs-figures figure-6`, 18 s (checks the frozen snapshot's `receipt.json`, then draws) | **No stager path for v23**: the `figure_6` stager reads the run records `run/run_arm.sh` has written since 2026-11-12, which the v23 arms predate. Use [Step 4](#step-4-score-and-draw-the-figure): `figure_pipeline/run_all.py` (CPU, about 30 min) on the four arms in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen_main_lag1` (masks also in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s11`), with the build in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/BFS2_Projects/Project_Liberali_Organoid/figure_preprocessing_ablation/v9_main_lag1`, then [Step 5](#step-5-freeze-into-bfs-paper-figures) `stage_snapshot.py` | Raw OME-Zarr `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets/W1-P11` (not public). Steps 1–3 below (`run/run_arm.sh`, GUI or headless) or Beaker `fig6_window`, `fig6_ft_dn`, `fig6_ft_raw`, `fig6_hoct` (all collected by 2026-11-16). Those routes reproduce the 2026-10-31 rerun, not v23 (no `track_reclaim_lag_frames`); the HOCT environment is `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/hoct_env/hoct_env.tar` |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/figure_6.pdf` = `.ai` | `4ef8d0d126a7aeb8f06a765052b0563aa8fb8b8daaa7582ff967ac6158eeb83e` |

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For Figure 6: `fig6_window`, `fig6_ft_dn`, `fig6_ft_raw` and `fig6_hoct` were all collected. They reproduce the 2026-10-31 rerun, not v23. Those results have not been compared in this guide yet.

> **Update 2026-12-05.** Two statements of this section are out of date. "`bfs2/tracking` has no commit after `f75a19f2c`" described `1f79d49aa`; main `8a67368df` has five later commits that change code under `bfs2/tracking` (#915, #920, #921, #926 and #945), and re-tracking v23's masks on it still gives v23's tracking ([What reproduces exactly](#what-reproduces-exactly)). The "Curated lineage" row of the route table speaks only of the segmentation reruns; the tracking reruns it starts from also differ on main, from #848 on ([The stock-model tracking runs](#the-stock-model-tracking-runs-which-bfs-re-makes-them)).

BFS main is `1f79d49aa` (v2.41.0). Nothing was run on the GPU for this section: Figure 6 has no run on
`1f79d49aa`, and the checks below are CPU checks made on 2026-11-12.

**What the published Figure 6 (v23) was built from.**

- **Preprocessing.** The published arms' images, made on 2026-10-27/28 by BFS `e0babdffa` plus the membrane-folder
  change of #848 (the same preprocessing code as `172e3ef74`). Not rerun.
- **Segmentation.** BFS main `df2b8ce56` (v2.39.0, TensorRT 11.4, the v5 plan `2a1535d2…`), 2026-10-30/31
  (`republish_v5\s11`).
- **Tracking.** BFS main `f75a19f2c` (#903, `track_reclaim_lag_frames=1`) on the CPU, 2026-11-11. HOCT ran on the
  same masks.
- **Figure.** `<PROJ>\figure_preprocessing_ablation\v9_main_lag1`. bfs-paper-figures #28 (merge `b9e05d5`) publishes
  it: `figures/figure_6.pdf` is `04b07bd1…` and `figure_6.svg` is `8cb3a90f…`, both equal to the build's
  `figure/fig.{pdf,svg}` (checked 2026-11-12).
- **Text.** bfs-paper #19, merged 2026-11-12 as `2e3bcb9`. The paper's text is a copy-edit of
  `fig6_manuscript_text.md`, with the same numbers.

**Which BC(2).** This guide gives BFS denoised a BC(2) of 0.73 in some places and 0.79 in others. Both values are
right, and both are scored against the same gold lineage (T12–T262, 3,591 gold nodes). The four builds have
identical `gold_inputs.csv` and `gold_lineage_summary.csv`. The difference is the tracking setting:

| Build | Masks | Tracking (`track_reclaim_lag_frames`) | BFS denoised TRA / BC(2) | BFS raw TRA / BC(2) |
|---|---|---|---|---|
| v9 (2026-10-28) | published (`172e3ef74`, v4 plan) | `172e3ef74` (0) | 0.991 / 0.73 | 0.986 / 0.61 |
| S11 rerun (2026-10-31) | main `df2b8ce56` (v5 plan) | `df2b8ce56` (0) | 0.991 / 0.73 | 0.985 / 0.60 |
| v22 (2026-11-10) | published | `e003064fc`, the #903 branch (1) | 0.991 / 0.79 | 0.986 / 0.65 |
| **v23 (published)** | main `df2b8ce56` | main `f75a19f2c` (1) | **0.991 / 0.79** | **0.985 / 0.63** |

The published figure and the paper ("TRA was 0.991 and BC(2) was 0.79") report v23. The 0.73 in
`../regen_main/MAIN_2_39_RERUNS.md` and the guide index is the 2026-10-31 S11 rerun, which ran before #903
existed. (Values read from each build's `data/gold_ctc.csv`.) "S11" is the name that rerun's jobs and folders
carry, from a draft that had moved the figure to S11. In the merged manuscript (bfs-paper `2e3bcb9`) this is Figure 6,
and Figure S11 is the assistant session.

**What changed on main since `df2b8ce56`.** Read from the diffs, none of these commits should change this route's
outputs. None of them has been run on it.

- **Tracking.** `bfs2/tracking` has no commit after `f75a19f2c`: v23's tracking is main's. Between `f75a19f2c` and
  `1f79d49aa`, `bfs2/` changes only in its version string.
  - A CSV without a `track_reclaim_lag_frames` row tracks with 0, the registry default.
  - The `mouse_organoid_mitotic` profile's value of 1 is written only into a project whose `track_profile` is
    still `auto`. These CSVs name the profile, so the row decides.
- **Segmentation (3-D flows, mitotic correction, TensorRT FP16).**
  - #879 and #882 change the 2-D and 2D+stitched paths. A `3d_flows` nuclei engine keeps 1 input channel, and the
    stitch threshold is read only on the stitched path.
  - #894 changes how TensorRT is imported, and #873 how RAM budgets are sized.
  - The engine version is still 5.
- **Preprocessing (fixed black-reference offset, crop, Cellpose 3 denoise with constant normalisation).**
  - These commits do not apply:
    - #900: z-attenuation, off here.
    - #902: `selfcal_reference_tp`, for the selfcal recast.
    - #892: the dynamic-adjustment record.
    - #880: a blank crop box for TIFF inputs. This input is an OME-Zarr, and the file list gives the box.
  - #872 only chooses the GPU the CP3 subprocess runs on.
- **Others.** #877, #878, #881, #884, #890, #893 and #897 change features, classification, plate loading and the
  GUI, which these runs do not call.

A rerun on `1f79d49aa` with v23's plans should therefore give v23's masks and tracks. It has not been run.

**Checks made 2026-11-12 (CPU).** Commands and outputs:
[`verification/main_1f79d49aa/`](verification/main_1f79d49aa/) (`commands.sh`, `*.out`).

- **v23's outputs** were hashed again with `sha256sum -c` against `expected/*_main*.sha256`: 1,200 + 1,200 masks,
  662 + 662 BFS tracking files and 601 + 601 HOCT files. None failed.
- **The pinned CSVs** were checked on `1f79d49aa`, on copies (`run/fig6_bfs_{denoised,raw}.csv`):
  - Each has 4 columns and 826 rows, every key registered, and no duplicates.
  - The migration adds 46 registered rows with their defaults. Most are classifier-benchmark, embedding, profiling
    and plate keys. The rest are `seg_roi_extend_dim_edges=True`, `seg_roi_timeout=0`, `seg_skip_roi_if_slow=True`,
    `seg_tensorrt_exact=False` and an empty `selfcal_reference_tp`, the values v23's segmentation ran with.
  - `params_to_{preprocess,segmentation,tracking}_request` accept them: `3d_flows`, TensorRT, bf16, the anchored
    tile grid, lag 1 and the backward split.
  - Apart from the model, CP3 Python and denoise-engine paths and the GUI's `pipeline_run_features`, they equal
    v23's as-run CSVs (`regen_main_lag1\fig6_ft_*\configs`).
  - The ten `projects/*.csv` pass the same checks.
- **Beaker `fig6_ft_dn`** (image v2.40.0, L40S, 2026-11-09/10; local copy
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_fig6_ft_dn_v2.40.0`), its `SHA256SUMS` against `expected/`:
  - the raw crop: 1,200/1,200 byte-identical to the published arm;
  - the denoised images and the masks: 0/1,200 each, as expected with plans built fresh on another GPU.

  Its object-level comparison is `fig6_hoct`'s post step, which has not run.
- **Manifests.** `run/as_run/SHA256SUMS`, and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s11_lag1/SHA256SUMS` (both the copies and their
  sources), match.
- **Text.** `manuscript_text.py` was rerun on `v9_main_lag1`. See the route table.

| Route | Tier | Status on `1f79d49aa` | Evidence, and what is missing |
|---|---|---|---|
| Import the frozen snapshot (Step 5: `bfs-figures figure-6`, `publish-figures figure-6-draft`) | 1 | valid_static | The commands are on bfs-paper-figures `b9e05d5`, and #28 used them. Not run today: the figures may be frozen for submission. |
| Stage from a run folder (bfs-paper-figures PR #29: `scripts/stage_fig6_from_run.py`, then `rebuild_from_run.py`) | 1 | valid_static | Branch only when checked (head `db44e24`; #29 merged on 2026-11-12 as `3cc50a8`), with the v23 layout. Its combined check rebuilt Figure 6 pixel-identical. It needs each BFS arm's `resources.json`, `started_preprocess_segment.txt`, `run_track.log`, `DONE_track` and `code_base_tracking.txt`, and HOCT's `RES/res_track.txt`, `frame_map.txt`, `resources.json` and `DONE_hoct`. |
| Headless from raw (Steps 1–3: `prepare_project.py`, `run_arm.sh`) | 2 | fixed | Until today, `run_arm.sh` wrote none of `started_preprocess_segment.txt`, `code_base_preprocess_segment.txt` or `code_base_tracking.txt`, which Step 4 and the #29 stager read. It writes them now (tested with a stubbed `bfs batch`). `bfs batch` and its `--stages` / `--output-dir` route through `CSVParityBFS2CLI` at `1f79d49aa`. Main has no `reproducibility/` folder, and this branch's bfs2 lacks #903, so run from a main checkout with this branch's scripts (Step 1's note). Not run on `1f79d49aa`. From raw, main rebuilds both TensorRT plans (it ignores the bundle's v4 plans), so compare scores, not bytes. |
| v23's bytes: segment the published preprocessed images, then re-track (`../regen_main/s11/`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s11_lag1/bin/retrack.py`) | 2 | valid_static | Ran on `df2b8ce56` / `f75a19f2c` (v23). It needs the v5 plan `2a1535d2…` in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/s11/models/` (`SHA256SUMS` there). |
| GUI (Step 2) | 2 | valid_static | Every button and box the steps name exists on main. It ran only on `172e3ef74` (the window). |
| Beaker, the guide's command (`../common/beaker_run.py plan`, then `run`) | 2 | valid_static | Every flag exists. `--image latest` resolves the newest release, and whether a v2.41.0 image exists was not checked. `--image derekt/bfs2-gpu-main-df2b8ce56` repeats the 2026-11-01 run. |
| Regen routes `fig6_window`, `fig6_ft_dn` (`../regen/routes/validation.yaml`), `fig6_ft_raw`, `fig6_hoct` (`fig6_s10_s11.yaml`) | 2 | broken_open (for v23) | `fig6_window` and `fig6_ft_dn` are collected (v2.40.0); `fig6_ft_raw` and `fig6_hoct` are pending. They are a route to the S11 rerun, not to v23. See the notes below the table. |
| Score and draw (Step 4: `figure_pipeline/run_all.py --in-place`) | figure build | fixed | `figure_pipeline/` was v9's `config.py` and README with v22's scripts. It is now the v23 build's code: all 41 files of the published `code_manifest.csv` match. Not run today (about 30 CPU-minutes, and the possible figure freeze). |
| Manuscript text (`manuscript_text.py`) | figure build | fixed | It named `172e3ef74` for segmentation and tracking. It now reads both commits from the build. Rerun on `v9_main_lag1`: only that sentence, "separate `bfs batch` invocations" and the legend's first sentence changed. |
| Fine-tune (`bfs train`) | 2 | valid_static | Every flag used here exists on `BFS2CLI.train`, and `CSVParityBFS2CLI` defines `train`. GPU training is not bit-reproducible: use the shipped weights. |
| Curated lineage (`curation/run_curation.py`; `setup_work.py` with `projects/`) | 2 (supplementary tables) | valid_static | The CPU chain was not rerun today (2–6 minutes). The stock-model reruns copy v4 plans, which main does not use, so on main they are not byte-identical. Update 2026-12-05: the tracking reruns (`setup_work.py tracking`) are not byte-identical on main either, from #848 on, and a B7 run made there does not hold the curated lineage. The chain needs the archived runs, or runs re-made on the pinned commits ([The stock-model tracking runs](#the-stock-model-tracking-runs-which-bfs-re-makes-them)). |
| Napari comparison (`scripts/compare_tracking_napari.py`) | inspection | not_available on main | It is added by this branch (PR #841) and is not on `1f79d49aa`. |

Notes on the regen routes:

- **Their CSVs.** They feed the v9 arms' CSVs (`regen\fig6_ft_*\configs`), which have no `track_reclaim_lag_frames`
  row, so tracking runs with 0. v2.40.0 also predates #903.
- **What their post steps compare.** They compare against `republish_v5\s11` and the published v9 arms, and rerun
  the v9 pipeline.
- **Missing records.** A delivery holds the outputs, `configs/` and `paths_csv/`. It has no `resources.json`,
  `started_preprocess_segment.txt`, `run_track.log`, `DONE_track`, `code_base_*.txt` or `models/SHA256SUMS`, so
  neither Step 4's `00_check_inputs.py` nor the #29 stager can read it.

**What remains.**

- **A run on `1f79d49aa`.** At least the v23-bytes route, which needs the GPU, is deferred while the S10 benchmark
  runs.
- **Regen routes for v23.** They need `run/fig6_bfs_*.csv` (or v23's as-run CSVs), comparisons against
  `regen_main_lag1` and v23's build, and the run records. The regen owners have to make that change.
- **The data bundle.** It does not list v23's data: the `regen_main_lag1` arms, the `v9_main_lag1` build, the v5
  plan and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/fig6/figure_6_11_11_final_v23.pdf`.
- **Restaging and rebuilding.** Neither was done here, because of the possible figure freeze.

## What you need

| Item | Where (workstation) | In the data bundle |
|---|---|---|
| Raw data: `fused.ome.zarr` (2 channels: C0 H2B nuclei, C1 mG membrane) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets/W1-P11/roi00/fused.ome.zarr` | yes (`../datasets.csv`) |
| Fine-tuned model, its TensorRT plan, the Cellpose 3 denoise weights and plan (`SHA256SUMS`) | `<PROJ>\sweeps\finetune\regen\fig6_ft_dn\models\` (engine version 4, which BFS main no longer loads; v23's version 5 plan of the same model, `2a1535d2…`, is in `D:\BFS_repro_main_20261027\republish_v5\s11\models\`) | the v4 folder yes; the v5 plan is in no `../datasets.csv` file list (2026-11-12) |
| Gold divisions (52 hand-clicked divisions T13–T400; the file's 5 other entries hold no clicks) | `<PROJ>\sweeps\finetune\retrack\final_sweep\tools\gold_v7_divisions.json` | yes |
| Reviewed T300 founder reference (two review rounds, 14 corrections, nothing pending) | `…\final_sweep\tools\founder_reference.json` | yes |
| Gold masks T12–T262 (251 frames) | `…\final_sweep\goldmask_fix10\segmented\FixedOffsetCorrected_Crop_3d_flows\fused.ome_S0\` | yes |
| Curated reference lineage (supplementary tables only) | `<PROJ>\sweeps\seg\B4_op\lineage_edits\final\` | yes; how it was built: `curation/README.md` |
| BFS tracking run the curated lineage was built on (read by stage `01_load_and_cache`). Use the archived run: BFS from #848 on tracks it differently ([pin](#the-stock-model-tracking-runs-which-bfs-re-makes-them)) | `<PROJ>\sweeps\seg\B4_bfs_T1_600\` (its masks are symlinks into `G_seg_b`) | yes (`../datasets.csv`: `fig6_run_B4_T1_600`, `fig6_run_G_seg_b`) |
| Lineage-override run (read by stage `03b_ctc` and the override check in `run_all.py`). Use the archived run: BFS from #848 on refuses the override ([pin](#the-stock-model-tracking-runs-which-bfs-re-makes-them)) | `<PROJ>\sweeps\seg\B7_bfs_T1_600_override_resolved\` | yes (`../datasets.csv`: `fig6_run_B7_override`) |
| BFS | commit `172e3ef74` (PR #848, branch `feat/mitotic-mask-correction`) for v9. v23: segmentation on main `df2b8ce56`, tracking on main `f75a19f2c`. Main at the 2026-11-12 status check: `1f79d49aa`; main at the 2026-12-05 checks: `8a67368df`. The stock-model tracking runs: main `d41ef7154` to `a16db1a7d` ([pin](#the-stock-model-tracking-runs-which-bfs-re-makes-them)) | GitHub |
| Python environments | `bfs2-trt11` (torch 2.14.1+cu132, TensorRT 11.1, Cellpose 4.2.1.1), `bfs2-cp3` (Cellpose 3.1.1.3, TensorRT 11.1), `hoct`. On BFS main: `bfs2-t114` (torch 2.15.0+cu134, TensorRT 11.4) and `bfs2-cp3-t114` | `../env/*.pip.txt` |
| Figure pipeline (scoring + artwork) | `<PROJ>\figure_preprocessing_ablation\v9_main_lag1\` (v23; v9 was `…\v9\`) | `figure_pipeline/` here |
| Project scripts the figure pipeline calls (sha256 as read 2026-11-12) | `<PROJ>\analysis\verify_override_run.py` (`9b130229…`, called by `run_all.py`), `<PROJ>\sweeps\divfix\score_div.py` (`efc027c0…`, called by `05c_resolved_summary.py`), `<PROJ>\sweeps\ablation\ctc_to_json.py` (`6cb640d8…`, called by `tests/test_metrics.py`) | not listed in `../datasets.csv`; `curation/verify_override_run.py` is a different version |

**GPU.** The published outputs were made on NVIDIA RTX PRO 5000 Blackwell (sm_120) GPUs with the shipped
TensorRT plans. A plan only loads on the GPU model and TensorRT version that built it. On another GPU BFS builds
a new plan, TensorRT picks different kernels, and the masks differ by a few voxels at object boundaries: the
pipeline still runs, but the outputs are not byte-identical (see "What reproduces exactly").

## Step 1. Make the two BFS projects

```bash
cd <BFS checkout at 172e3ef74>
R=reproducibility/fig6_liberali/run
python $R/prepare_project.py --arm denoised --project <work>/fig6_ft_dn --zarr <bundle>/fused.ome.zarr \
    --models <bundle>/models --cp3-python <bfs2-cp3 env>/bin/python
python $R/prepare_project.py --arm raw --project <work>/fig6_ft_raw --zarr <bundle>/fused.ome.zarr \
    --models <bundle>/models
```

**On BFS main (2026-11-12).** BFS main `1f79d49aa` has no `reproducibility/` folder until PR #841 merges. The bfs2 of
PR #841's branch stops at main's `10021906b`, so it lacks #903 (and #904 and the v2.41.0 release) and does not
read `track_reclaim_lag_frames`.

- **Where to run.** `cd` into a checkout of main and call `prepare_project.py` and `run_arm.sh` by their path in this
  branch's checkout. `run_arm.sh` checks that bfs2 is imported from the current folder, and it records that folder's
  commit.
- **Environments.** Use `bfs2-t114` (`../env/bfs2-t114.pip.txt`) and `bfs2-cp3-t114`.
- **Status.** See [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

Each project gets `configs/processing_parameters.csv` (the whole configuration: preprocessing, segmentation and
tracking in one file), `paths_csv/file_list.csv` (crop z 24–92, y 0–448, x 32–480; T1–T600) and a verified copy
of the models. The two CSVs, `run/fig6_bfs_denoised.csv` and `run/fig6_bfs_raw.csv`, are the as-run CSVs with the
model locations replaced by `{MODELS}` / `{CP3_PYTHON}` and the Pipeline page's Feature Extraction box off. They
differ from each other in two rows only:

| Row | denoised | raw |
|---|---|---|
| `denoise_enabled` | True (Cellpose 3 `denoise_cyto3`, constant normalisation, C0 raw max 3200, C1 raw max 16000) | False |
| `seg_roi_manual_threshold` | 1500 | 75 (raw intensities) |

Settings that matter, all in the CSV:

- Preprocessing: fixed black-reference offset, crop, and (denoised arm) Cellpose 3 denoising of both channels.
  C1 is the membrane image of the mitotic correction; in the raw arm it is the raw C1.
- Segmentation: `seg_model_nuc` = the fine-tuned weights, 3-D flows, TensorRT FP16;
  `seg_mitotic_correction=true` with `seg_mitotic_correction_membrane_dir=.` (the C1 file beside each C0 file).
- Tracking: `track_profile=mouse_organoid_mitotic` with `track_merge_split_backward=True`. The CSV sets
  `track_use_gpu=False`, but that setting does not reach the overlap matcher. With CuPy installed and a GPU visible,
  the matcher builds the cost matrix on the GPU for every frame pair with at least 4,096 candidate pairs (most
  frames after the first divisions) and solves the assignment on the CPU. The published runs had a GPU visible.
  On the published masks with #903 (2026-11-11, v23's control), a CPU-only run gave the same tracks as a run with a
  GPU visible, in both arms.

## Step 2. Run BFS: headless or GUI (identical outputs)

**Headless.** `run/run_arm.sh` runs preprocessing + segmentation, then tracking under `run/monrun.py` (wall time,
peak RAM, GPU memory for panel g), then HOCT (step 3):

```bash
cd <BFS checkout at 172e3ef74>        # cwd decides which bfs2 is imported; the script checks it
BFS_PY=<bfs2-trt11>/bin/python HOCT_PY=<hoct>/bin/python GPU=0 IDLE_WAIT=1 \
  bash reproducibility/fig6_liberali/run/run_arm.sh <work>/fig6_ft_dn  <work>/hoct_ft_dn
BFS_PY=… HOCT_PY=… GPU=1 IDLE_WAIT=1 \
  bash reproducibility/fig6_liberali/run/run_arm.sh <work>/fig6_ft_raw <work>/hoct_ft_raw
```

The archived HOCT arms (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen/hoct_ft_{dn,raw}`)
hold every regular file of the workstation arms but not their `stage/` folders, which are 1,200 symbolic links each
(not copied, 2026-11-17). `setup_work.py hoct` rebuilds `stage/` in a work folder, as `s11_view.py` does in its view.

The BFS steps are plain `bfs batch` calls, so they can also be typed by hand:

```bash
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages preprocess,segment --output-dir <proj>
python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
    --stages track --output-dir <proj>
```

**GUI.** `streamlit run BFS.py` from the same checkout, then:

1. Sidebar: **Change project** → Project Root = `<work>/fig6_ft_dn` (Enter).
2. **Load Data** → **CSV File of Paths** → select `file_list.csv` → **Load Selected CSV** → **Save & Mark Complete**.
3. **Pipeline** → **Pipeline Steps**: Preprocessing, Segmentation and Tracking ticked; Feature Extraction,
   Force Rerun All and Dry Run unticked (the CSV already sets this).
4. **Run Pipeline** → **Save & Run Pipeline**.

Tested on the window T95–T115 (`gui_parity/`): the GUI run and the headless run of the same CSV gave
**identical outputs**, 84 preprocessed images, 42 segmentation and corrected masks, 21 tracked masks and the same
14 tracks (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig6_liberali/gui_parity/cmp_window_headless_vs_gui.txt`, made by `run/cmp_runs.py`). Saving from the GUI rewrites
21 CSV rows (detected voxel sizes and channel names, the project paths, `stages_completed`, boolean spelling);
none of them changes a result. Screenshots of each step and the Playwright driver are in `gui_parity/`.

**Beaker.** These are the same two `bfs batch` calls, from the same project CSV and file list, run inside the
image of BFS main `df2b8ce56` (`derekt/bfs2-gpu-main-df2b8ce56`; `beaker_run.py` now defaults to the latest release's image, so pass
`--image derekt/bfs2-gpu-main-df2b8ce56` to repeat these runs exactly). Main contains #848, the
code these runs used, and later commits. The helper is [`../common/beaker_run.py`](../common/BEAKER.md). For one
arm, from the project `prepare_project.py` made (this command ran unchanged on 2026-11-01, below):

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"
$B plan <stage>/fig6_ft_dn --run fig6_ft_dn --stages preprocess,segment --stages track \
    --params <work>/fig6_ft_dn/configs/processing_parameters.csv --filelist <work>/fig6_ft_dn/paths_csv/file_list.csv \
    --upload $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets/W1-P11/roi00/fused.ome.zarr --zarr-timepoints 1-600 \
    --upload <work>/fig6_ft_dn/models/liberali_cpsam_v5_epoch_0070          # 19.2 GB uploaded
$B run <stage>/fig6_ft_dn            # then status, fetch and clean (../common/BEAKER.md)
```

`--zarr-timepoints` uploads only the frames the file list reads. HOCT (step 3) and the panel g timing are not part
of the Beaker route: HOCT runs from `run_arm.sh` on a workstation, and timings on a cluster GPU are not comparable
with the workstation's. The window T95–T115 is the
Beaker test case ([`../common/BEAKER.md`](../common/BEAKER.md#what-was-tested)). It ran on Beaker on 2026-10-28
(workload `01M61TBE1SWC9RA92PNMR2YQTS`, an L40S, image of `568fced4e`): the raw crop is byte-identical to the
headless run, and the denoised images, masks and tracks differ only at boundary pixels, with the same objects and
track ids in every frame (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_window_test.out`).

On the `df2b8ce56` image both ran ([`../regen_main/beaker/`](../regen_main/beaker/README.md)):

- **The window** (2026-10-31, workload `01M698QRN4W0KXSG21BD2E8EX4`, 15 min): raw crop 42/42 identical to the
  headless run, denoised 42/42 identical to the 2026-10-28 Beaker run. Against headless: masks 182/182 matched, and
  the tracks have the same counts and id sets in 21/21 frames.
- **The full denoised arm `fig6_ft_dn`** (2026-11-01, workload `01M6ANFB0DQ9H7CR8T7YESAYS3`, 8.7 h): raw crop
  1,200/1,200 identical to the published arm. Against the headless run on `df2b8ce56`: masks 25,836 against 25,838
  with 25,815 matched; tracks 382 → 384, divisions 133 → 134; 99.36% of matched objects follow their track's
  majority mapping. For scale, the published arm against that headless run is 98.12%.

**Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31.** This table and the bullets below it are the record
of that date. "Current main" in them means `df2b8ce56`. For `1f79d49aa`, see
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

| Stage | GUI | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| Preprocess (crop, denoise) | **executed on GPU** (2026-10-27, `172e3ef74`, window T95–T115 of the denoised arm only; `gui_parity/`) | **executed on GPU** (2026-10-27/28, `172e3ef74`, both full arms: the published run). Not rerun on `df2b8ce56` | **executed on GPU** (window T95–T115: 2026-10-28 on the image of `568fced4e`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_window_test.out`, and 2026-10-31 on the image of `df2b8ce56`; the full denoised arm `fig6_ft_dn`: 2026-11-01 on the `df2b8ce56` image, [`../regen_main/beaker/`](../regen_main/beaker/README.md)). The raw arm was not run on Beaker. |
| Segment (with the mitotic correction) | **executed on GPU** (2026-10-27, `172e3ef74`, the window only) | **executed on GPU** (2026-10-27/28, `172e3ef74`, both arms; and 2026-10-30/31 on `df2b8ce56`, both arms, `republish_v5\s11\`) | **executed on GPU** (the window, as above; the full denoised arm, 2026-11-01: 25,815 of 25,836 masks matched against headless on `df2b8ce56`) |
| Track (BFS) | **executed on GPU** (2026-10-27, `172e3ef74`, the window only) | **executed on GPU** (2026-10-27/28, `172e3ef74`; and 2026-10-31 on `df2b8ce56`, both arms) | **executed on GPU** (the window, as above; the full denoised arm, 2026-11-01: 384 tracks against 382, 99.36% of matched objects on their track's majority mapping) |
| HOCT | not available (HOCT is not in the app) | not available (HOCT CLI, `run_arm.sh` step 3; it ran on the `df2b8ce56` masks on 2026-10-31) | not available (not part of the Beaker route) |
| Score and draw | not available (figure pipeline) | not available (figure pipeline, Step 4; re-run on the `df2b8ce56` arms, its last step stopped) | not available (figure pipeline) |

- **The run on current main.** The S11 rerun ran the published arms' own CSVs, with only the model and denoise-cache
  locations moved, on `df2b8ce56` with `/home/derekt/envs/bfs2-t114`. It ran
  `republish_v5\s11\bin\run_job.sh` → `s11_job.py`, archived in [`../regen_main/s11/`](../regen_main/s11/):
  - one job builds the v5 TensorRT plan;
  - 16 jobs run `python -m bfs2.cli batch <chunk>/configs/processing_parameters.csv <chunk file list> --stages segment
    --output-dir <chunk>`, each on a frame range set through the file list's `tp_start`/`tp_end`;
  - two jobs run `--stages track` under `run/monrun.py`;
  - two jobs run HOCT.
- **What it gave.** Mask Dice 0.9994 and 0.9993 against the published arms, and one Results paragraph changes
  ([`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-6--s11-the-organoid-figure)).
  Preprocessing was not rerun: the jobs copy the published segmentation inputs and check their sha256 against
  `expected/`.
- **Commands for current main (2026-10-31: `df2b8ce56`).** The commands above, with the checkout at `df2b8ce56`
  instead of `172e3ef74`. `172e3ef74` is not on main, and main contains its change (#848). On `1f79d49aa`, see
  Step 1's note.
- **The Beaker image was main `df2b8ce56` on 2026-11-01**, the same code as the headless rerun. The full denoised arm
  ran on it (Beaker, above). The first image, `568fced4e`, predates #864. The regen queue's runs of 2026-11-09/10
  used the v2.40.0 image ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).
- **Raw inputs.** `fused.ome.zarr` is on the local F: drive and in the data bundle (`../datasets.csv`). It is not on
  `\\allen`.

## Step 3. HOCT

`run_arm.sh` links `t000…` to the BFS project's own preprocessed images and segmentation masks, from the file list's
first frame (`t000…t599` = T1–T600 for the full arms; `frame_map.txt` records the pairing), and
runs the unmodified HOCT CLI through `../common/hoct_cuda_first.py`:

```
hoct track <stage>/images <stage>/masks -o <hoct dir>/RES -f ctc --overwrite -d cuda --scale 1 --scale 2.0 --scale 0.26 --scale 0.26
```

HOCT falls back from Gurobi to SCIP; the published runs used SCIP (the log line `Solver failed with Gurobi, trying
Scip` must be present). A Gurobi licence on the machine silently changes the solver: see `../ctc/README.md` §4.

## Step 4. Score and draw the figure

The figure pipeline is in `figure_pipeline/`, a copy (code only) of v23's build,
`<PROJ>\figure_preprocessing_ablation\v9_main_lag1`. Every file equals the published `code_manifest.csv`
(bfs-paper-figures `b9e05d5`, checked 2026-11-12). Until 2026-11-12 it held v9's `config.py` and `README.md` with
v22's scripts.

- **Where it sits.** Two levels below the project root (`<PROJ>/figure_preprocessing_ablation/v9_main_lag1`).
- **What it reads.** The four arms come from
  `<PROJ>/sweeps/finetune/regen_main_lag1/{fig6_ft_dn,fig6_ft_raw,hoct_ft_dn,hoct_ft_raw}` (`config.py`: `PUB_REGEN`,
  `REGEN`, `ARM_RUN`). Panel g's timing comes from `<PROJ>/sweeps/finetune/regen/timing_idle` (`TIMING_RUN`). v9's
  build read all of these from `regen`.
- **Scoring your own arms from Steps 1–3.** Point `PUB_REGEN` and `REGEN` at the folder that holds them.
- **Run records it needs.** `00_check_inputs.py` and `11_revision_deliverables.py` read these records:
  - from each BFS arm: `started_preprocess_segment.txt`, `run_track.log`, `DONE_track` and `resources.json`;
  - from the denoised arm also: `models/SHA256SUMS` and `code_base_preprocess_segment.txt`;
  - from the folder that holds the arms: `code_base_tracking.txt`.

  `prepare_project.py` copies `models/SHA256SUMS` with the models. `run_arm.sh` writes the rest, and has written
  the `started_*` and `code_base_*` records since 2026-11-12.
- **Project scripts it calls.** `run_all.py`, `05c_resolved_summary.py` and the unit tests call three scripts that
  sit in the project, not here (table in "What you need").

```bash
cd <PROJ>/figure_preprocessing_ablation/v9_main_lag1
CUDA_VISIBLE_DEVICES= <bfs2-trt11>/bin/python run_all.py --in-place     # ~30 min, CPU only
```

`00_check_inputs.py` refuses to score unless every arm finished, covers T1–T600, and its CSV has the settings
above; it writes `data/source_manifest.csv` (sha256 of every input). The stages score detection against the gold
masks (`03e_goldmask.py`), divisions against the gold divisions with the strict and hidden-daughter readings
(`03d_gold.py`, also split into the panel d windows), the reviewed T300 founders (`03d_gold.py`), the gold lineage
(`03f_gold_lineage.py`: the gold masks linked by overlap, the gold divisions as the only mother-daughter links,
every uncertain link in `data/gold_lineage_flags.csv`; the matched, false and missed calls for panel e are in
`data/gold_division_calls.csv`) and every arm against it (`03g_gold_scores.py`: CTC metrics
and founders at T100, T200 and T262), the curated-reference tables for the supplement, stability and cost, then draw the panels and write `figure/fig.{pdf,svg,png}`, `figure6_caption.md` and the layout checks.

Panel g reads each tracking step's `resources.json` from `<PROJ>/sweeps/finetune/regen/timing_idle/<run>`
(`config.py`, `TIMING_RUN`) when that folder exists, and from the arm itself otherwise. `05_cost.py` labels a
measurement idle only when `run_arm.sh` wrote `idle_before_<step>.txt`, which it does with `IDLE_WAIT=1` once the
GPU has stayed below 10% use for 30 s. On a dedicated machine the arms from Step 2 are therefore enough. On the
analysis workstation the published arms were run by `run/as_run/finish_arms.sh` while the Figures 2–4 republish
shared both GPUs. GPU memory under WSL can only be read for the whole device, so those numbers were not per-run
measurements. `run/as_run/time_tracking_idle.sh` then paused the republish, let it drain and reran the four
tracking steps with `run_arm.sh` and `IDLE_WAIT=1` on a copy of each arm's masks. The reruns reproduced the
scored outputs (see "What reproduces exactly"), and panel g shows their measurements.

## Step 5. Freeze into bfs-paper-figures

```bash
python reproducibility/fig6_liberali/stage_snapshot.py <PROJ>/figure_preprocessing_ablation/v9_main_lag1 <bfs-paper-figures checkout>
cd <bfs-paper-figures checkout>
uv run --frozen bfs-figures figure-6                   # checks every file against receipt.json, then imports
uv run --frozen bfs-figures build-data-provenance
uv run --frozen bfs-figures publish-figures figure-6-draft
uv run --frozen pytest -q
```

`stage_snapshot.py` replaces `data/liberali_organoid_draft/` with the artwork, every scored CSV, the gold inputs,
the captions and `analysis_source.zip`, and writes `receipt.json` (`status: final`) with the sha256 of each file.
The zip holds the pipeline code including `vendor/` with fixed timestamps; `figure_pipeline/` here is the same code
without `vendor/` (`figure_pipeline/vendor.txt` lists it).
- **v9 (2026-10-28).** The published `figures/figure_6.pdf` and `.svg` were byte-identical to the build's
  `figure/fig.pdf` (sha256 `a51a687f325212511de981efc4c7a835eb3da5b3994128c8fefc1557f96523d1`) and `fig.svg`
  (`5f849fce158e094bbf71e4c76c7c525997de01981e5afc08016e291c3607e617`). bfs-paper-figures commits: `1f60eb1`
  (snapshot) and `2ea7b32` (legend).
- **v23 (published 2026-11-12, #28, merge `b9e05d5`).** `figure_6.pdf` is
  `04b07bd18ca4355c1417768df52c61243bd4476a1de351f71f48c3c817d408e8` and `figure_6.svg` is
  `8cb3a90fd844e2cfe3021ca48ebb3e0b48233e443ddafcbd3b2f3b0fb526d11a`, equal to `v9_main_lag1/figure/fig.{pdf,svg}`
  (checked 2026-11-12).
- **The figures-repo stager (PR #29, not merged when checked; merged 2026-11-12 as `3cc50a8`).** `scripts/stage_fig6_from_run.py` makes the same dataset from run
  folders and a handoff, running this pipeline from `analysis_source.zip`.

The artwork is 180 × 320 mm
with 6 pt tick labels, so it is published through the draft route: `figures/figure_6_draft_status.json` records
`submission_ready: false` for two layout failures (the 180 mm width, where the journal takes 85, 114 or 174 mm,
and the 6 pt text) with nothing pending. The page is also taller than the CRM page (279.4 mm).

## Inspect the arms in napari

`scripts/compare_tracking_napari.py` (in the BFS repository, for any tracking results; it comes with PR #841 and is
not on main `1f79d49aa`) shows several runs on one
movie with an optional reference, and marks where the runs differ: a nucleus both runs detect that they link to
different successors, and a division only one run makes. It reads a BFS tracked folder (`tracking_data.json`), a Cell
Tracking Challenge folder such as HOCT's `RES` (`res_track.txt`; `frame_map.txt` maps its indices to frames) and a
folder of reference label masks, and loads every image and mask lazily, one frame at a time. Shift-J / Shift-K step
through the differences. For Figure 6, BFS denoised against HOCT denoised with the gold lineage as the reference:

```bash
R=<PROJ>/sweeps/finetune/regen; B=<PROJ>/figure_preprocessing_ablation/v9/data
python scripts/compare_tracking_napari.py \
    --run "BFS denoised=$R/fig6_ft_dn/tracked/FixedOffsetCorrected_Denoised_Crop_3d_flows_tracked/fused.ome_S0" \
    --run "HOCT denoised=$R/hoct_ft_dn/RES" \
    --reference "gold=$B/cache/gold_tracked" --reference-lineage $B/cache/gold_lineage.csv \
    --image $R/fig6_ft_dn/preprocessed/FixedOffsetCorrected_Denoised_Crop/fused.ome_S0 [--frames 200-262]
```

Run it in a Python with napari, such as a BFS2 install's `.venv`. It writes nothing but a centroid cache under
`~/.cache/bfs2/compare_tracking`. Checked without a display on T200–T262: every layer builds, BFS's
`tracking_data.json` centroids equal its masks' centroids (28/28 nuclei at T250), and it finds 5 link differences,
3 divisions only BFS makes and 4 only HOCT makes. The gold lineage itself is built by the figure pipeline
(`scripts/03f_gold_lineage.py`) from the gold masks and gold divisions. These paths are v9's arms and build, the
ones that check used. For v23's, set `R=<PROJ>/sweeps/finetune/regen_main_lag1` and
`B=<PROJ>/figure_preprocessing_ablation/v9_main_lag1/data` (not checked).

## What reproduces exactly

Tested on the analysis workstation (two RTX PRO 5000 Blackwell GPUs, the shipped TensorRT plans):

- **Preprocessing and segmentation repeat exactly.** The headless window run (T95–T115: a separate `bfs batch`
  from the raw OME-Zarr with the same CSV) gave the same bytes as the full denoised arm for all 42 raw-crop and
  42 denoised images and all 21 + 21 masks, before and after the mitotic correction. The denoised arm's raw crop
  and denoised C0 also equal, pixel for pixel, the preprocessing stored with the stock-model runs (600/600 frames
  each), and its denoised C1 equals the stored membrane stack on all 594 stored frames
  (`regen/fig6_ft_dn/cmp_preprocessed.txt`).
- **Tracking repeats exactly.** The panel g reruns tracked the same masks again. HOCT wrote byte-identical
  output (601 files per arm). BFS wrote byte-identical output except `tracking_graph.geff/.zattrs`, whose
  node-property entries come out in a different order; parsed as JSON the two files are equal. The other 661
  files per arm (tracked masks, `tracking_data.json`, CSVs, GEFF arrays) are identical. Since BFS #962
  (`2529bc3ed`, 2026-12-05) BFS writes those entries in name order, so the order no longer changes from run to
  run. The `.zattrs` hashes in `expected/` were recorded before #962, and the file also holds the format version
  of the installed geff package, so it remains the one file in which a rerun is expected to differ from
  `expected/`.
- **GUI and headless give the same outputs** (Step 2, `gui_parity/`).
- **Re-tracking with #903 repeats exactly.** On the published masks, with `track_reclaim_lag_frames` absent or 0
  the BFS tracks equal the published v9 arms; with 1, two runs of each arm wrote byte-identical outputs (662 files)
  apart from the GEFF `.zattrs` key order above (`expected/ft_tracked_bfs_{dn,raw}_lag1.sha256`).
- **v23's tracking code repeats v22 on v22's masks.** BFS main `f75a19f2c` with `track_reclaim_lag_frames=1` gave
  v22's tracks, object-to-track table and tracked masks exactly (600/600 per arm), on the CPU and with a GPU visible.
- **v23's tracking repeats on main `8a67368df` (2026-12-05, CPU).** Both BFS arms were tracked again on v23's
  masks; the logged tracking request equals v23's. 661 of 662 files per arm equal
  `expected/ft_tracked_bfs_{dn,raw}_main_lag1.sha256`: all 600 tracked masks, `tracking_data.json`, the CSVs and
  the GEFF arrays. The file that differs is `tracking_graph.geff/.zattrs`: the geff package of the `bfs2`
  environment that ran the check writes `geff_version` 1.2 and no `polygon` entry, and the published files have
  1.3 and the entry. That main has five commits under `bfs2/tracking` that are later than `f75a19f2c`, v23's
  tracking commit. The commits that tracked the figure's arms (`172e3ef74`, `e003064fc`, `f75a19f2c`) all have
  #848's gap-closing fix, which is why the figure is not among
  [the runs that changed](#the-stock-model-tracking-runs-which-bfs-re-makes-them).
- **The figure pipeline repeats exactly.** Two builds wrote byte-identical scored CSVs for 72 of 75 files. The
  other three hold the timing source, the acceptance-check wording and the code manifest, which changed between
  the builds. Every build re-checks its inputs against `data/source_manifest.csv`.
- **Expected outputs.** `expected/ft_*.sha256` hold the sha256 of every output of the four arms that the figure
  reads: preprocessed C0 and C1 (1,200 files per arm), masks (1,200 per arm), BFS `tracked/` (662 files) and
  HOCT `RES/` (601 files); `hash_ft.log` is the hashing run. A rerun on this workstation with the shipped plans
  should match them, apart from the `.zattrs` above. `expected/tracked_*.sha256` are the seven stock-model
  tracking runs, which match only on the BFS commits given in the next section.
- **On another GPU**, BFS builds new TensorRT plans, so the denoised images and the masks differ slightly at
  object boundaries and every later step inherits that. Compare the scores (`data/*.csv`), not the bytes.

### The stock-model tracking runs: which BFS re-makes them

Seven tracking runs made on stock-model masks in October 2026 are inputs here: none of them is one of the
figure's four arms. `setup_work.py tracking` with `projects/track_*.csv` lays them out again, and
`expected/tracked_*.sha256` are their recorded outputs.

| Run | Frames | What reads it |
|---|---|---|
| `B4_bfs_T1_600` | T1–T600 | the curation chain (`curation/README.md`) and figure pipeline stage `01_load_and_cache` |
| `B7_bfs_T1_600_override_resolved` | T1–T600 | B4's masks tracked with the curated lineage as a lineage override: stage `03b_ctc` and the override checks |
| `H4_minv100`, `B2_bfs_mitotic_group`, `M5_mitofix` | T7–T824 | the curation chain |
| `bfs_dn_mouse`, `bfs_raw_mouse` | T1–T600 | the stock-model arms of the table under "Update 2026-11-10" |

- **The pin.** The recorded outputs are those of BFS main from `d41ef7154` (#830, 2026-10-13, which added the
  `mouse_organoid` profile and the lineage override) to `a16db1a7d` (2026-10-21, the last commit before #842). No
  file under `bfs2/tracking` changes between the two. No release has this code: v2.37.2 is older than #830, and
  v2.38.0 already contains #842, #849 and #848. To re-make a run, run its tracking step with the working
  directory in a checkout of `a16db1a7d`, or of any commit back to `d41ef7154` (the working directory decides
  which bfs2 is imported, as in Step 2). That gives the recorded tracked masks and `tracking_data.json` byte for
  byte, on the CPU or with a GPU visible. Two files of the recorded lists are exceptions (next item):
  `tracking_graph.geff/.zattrs` is expected to differ, and `tracking_statistics.csv` has the recorded bytes only
  with a GPU visible.
- **Checked on 2026-12-05.** Runs were tracked again on copies of the record's masks and images, with the
  record's CSV.
  - **Masks and lineage.** `B4_bfs_T1_600` at `d41ef7154`, and `M5_mitofix` and `bfs_raw_mouse` at `a16db1a7d`,
    wrote the record's tracked masks (600/600, 818/818 and 600/600) and `tracking_data.json` byte for byte, on
    the CPU. B4 gave the same on `af04a0d79`, a commit of the #830 branch, on the CPU in the `bfs2` and
    `bfs2-trt11` environments and with a GPU visible.
  - **The whole tracked folder.** Against `expected/tracked_*.sha256` these CPU runs match 659 of 661, 877 of
    879 and 659 of 661 files. The two files that differ are `tracking_graph.geff/.zattrs` (see "Tracking repeats
    exactly") and `tracking_statistics.csv`. In B4 the CSV differs in the last digits of two columns:
    `integrated_distance` by at most 0.0006 and `linearity` by at most 1.5e-7. With a GPU visible (the
    `af04a0d79` run) B4's CSV has the record's bytes and 660 of 661 files match.
  - **Not re-run.** The other four runs were not tracked again on an old commit. `curation/README.md` records
    that H4, B2, M5 and B4 were byte-identical on `d41ef7154` on 2026-10-13.
- **From #848 on the runs differ, by design.** #848 (`60d807851` on main, 2026-10-28, first released in v2.38.0)
  includes a tracker fix: gap closing no longer extends a track past its own division. Before the fix, a track
  that had divided could be carried on across a missed frame to another nucleus. The code comment gives the case
  that showed it: on the gold masks of this organoid, track 26 divided at T217 and was carried on to another
  mother's daughter at T218. Main `8a67368df` with only that change taken out again (the test in
  `bfs2/tracking/gap_closing.py` that picks the tracks to extend, as it was before #848) tracks B4,
  `bfs_dn_mouse` and B7 as their records: the same tracks and 600/600 tracked masks, with B7's override applied.
  For those three runs, taking the fix out removes the whole difference.
- **Four runs also change between `a16db1a7d` and #848.** With the gap-closing change taken out of main,
  `bfs_raw_mouse`, `M5_mitofix`, `H4_minv100` and `B2_bfs_mitotic_group` still differ from their records (last
  column below). For `M5_mitofix` and `bfs_raw_mouse` that output is also the output of `a8f405eee`, the commit
  before #848, and the record's output comes back at `a16db1a7d`. Between those two commits `bfs2/tracking`
  changes in #842 (`2f8bea617`, 2026-10-22), #847, #849 (`1ad611a15`, 2026-10-26) and #855, all first released
  in v2.38.0. #847 and #855 are file-writing fixes by their titles, which leaves #842 and #849 as the likely
  source. No run separates them, and `H4_minv100` and `B2_bfs_mitotic_group` were not run on those commits. B4
  shows that these commits act together: it differs from its record from T165 on at `2f8bea617` (#842), and at
  `1ad611a15` (#849) it has the record's tracks and tracked masks again (its `tracking_data.json` differs in
  bytes from then on).

Main `8a67368df` against the records (CPU):

| Run | Tracked masks equal to the record | Frames whose tracked mask differs | Tracks / detections, record → main | With the gap-closing change taken out of main |
|---|---|---|---|---|
| `B4_bfs_T1_600` | 311 of 600 | T6–T13, T229–T323, T415–T600 | 386 / 25,362 → 389 / 25,365 | 600 of 600, the record's tracks |
| `bfs_dn_mouse` | 311 of 600 | T6–T13, T229–T323, T415–T600 | 386 / 25,362 → 389 / 25,365 | 600 of 600, the record's tracks |
| `B7_bfs_T1_600_override_resolved` | 0 of 600 | all (the override is refused, below) | 391 / 25,362 → 389 / 25,365 | 600 of 600, the record's tracks |
| `bfs_raw_mouse` | 313 of 600 | T31, T315–T600 | 407 / 25,396 → 410 / 25,396 | 313 of 600: T31 and T315–T600 still differ |
| `M5_mitofix` | 495 of 818 | T229–T323, T597–T824 | 744 / 51,865 → 747 / 51,861 | 770 of 818: T777–T824 still differ |
| `H4_minv100` | 222 of 818 | T229–T824 | 803 / 51,527 → 806 / 51,534 | 715 of 818: T722–T824 still differ |
| `B2_bfs_mitotic_group` | 313 of 818 | T229–T323, T415–T824 | 828 / 51,359 → 834 / 51,366 | 487 of 818: T459–T686 and T722–T824 still differ |

**Compare scores, not bytes.** The figure pipeline's own scoring stages (`03_tracking`, `03d_gold`,
`03g_gold_scores`) scored each record and the same run on main `8a67368df` against the gold lineage, the gold
divisions and the founder references:

| Run, record → main | TRA / BC(2), gold lineage T12–T262 | Division F1, T13–T272 (found/gold, false) | Division F1, T273–T400 | Founders T262 / T300 (reviewed) |
|---|---|---|---|---|
| `B4_bfs_T1_600` | 0.9801 / 0.538 → 0.9802 / 0.566 | 0.528 (14/27, 12) → 0.593 (16/27, 11) | 0.364 (8/15, 21), unchanged | 6/30 / 6/27 → 9/30 / 11/27 |
| `bfs_dn_mouse` | 0.9801 / 0.577 → 0.9802 / 0.566 | 0.566 (15/27, 11) → 0.593 (16/27, 11) | 0.364 (8/15, 21), unchanged | 9/30 / 12/27 → 9/30 / 11/27 |
| `bfs_raw_mouse` | 0.9583 / 0.327, unchanged | 0.421 (12/27, 18), unchanged | 0.350 (7/15, 18) → 0.390 (8/15, 18) | 0/30 / 0/27, unchanged |
| `M5_mitofix` | 0.9808 / 0.588 → 0.9808 / 0.577 | 0.566 (15/27, 11) → 0.604 (16/27, 10) | 0.356 (8/15, 22), unchanged | 11/30 / 12/27, unchanged |
| `H4_minv100` | 0.9790 / 0.510 → 0.9790 / 0.500 | 0.491 (13/27, 13) → 0.528 (14/27, 12) | 0.311 (7/15, 23) → 0.304 (7/15, 24) | 8/30 / 10/27 → 7/30 / 10/27 |
| `B2_bfs_mitotic_group` | 0.9801 / 0.577 → 0.9802 / 0.566 | 0.556 (15/27, 12) → 0.593 (16/27, 11) | 0.364 (8/15, 21), unchanged | 10/30 / 12/27 → 9/30 / 11/27 |
| `B7_bfs_T1_600_override_resolved` | 0.9800 / 0.552 → 0.9802 / 0.566 | 0.623 (19/27, 15) → 0.593 (16/27, 11) | 0.327 (8/15, 26) → 0.364 (8/15, 21) | 10/30 / 13/27 → 9/30 / 11/27 |

In the six runs without an override, TRA moves by at most 0.0001 and DET does not move. The division F1 over
T13–T272 rises in five of them and is unchanged in `bfs_raw_mouse`. BC(2), the held-out division F1 and the founder
counts move by one event or a few nuclei, up in some runs and down in others. B7 on main is B4 on main, so its row
shows the loss of the curated lineage, not a change in tracking quality.

- **B7's lineage override cannot be applied on a BFS from #848 on.** The override
  (`<PROJ>\sweeps\seg\B4_op\lineage_edits\final\lineage_override.csv`, 25,362 rows) names every detection by
  `(timepoint, object_id)`, and the object ids are those of the run after its corrective passes. BFS applies an
  override only if the run has every detection it names. On main the corrective passes cut different merged
  nuclei around one mitosis: the October tracker split an object at T415 into objects 61 and 62, and main splits
  objects 10, 18 and 8 at T421, T422 and T423 instead. Five override rows then name a detection the run does not
  have (T415 objects 61 and 62, T421 object 10, T422 object 18, T423 object 8). BFS logs
  `[lineage-override] … refused, the run's own tracking is kept` as an error, writes its own tracking (389
  tracks, where the override has 391) and exits 0, so read the log. With the gap-closing change taken out of
  main the override applies and B7 equals its record. Applying the curated lineage on a newer tracker would mean
  carrying it onto that run's detections, as curation step 7 does from B2 to B4, and checking it again. That has
  not been done.
- **What to do.**
  - **To use the runs as inputs** (the curation chain, stages `01_load_and_cache` and `03b_ctc`, the override
    checks), take the recorded runs, or re-make them on the pinned commits with a GPU visible. The curation
    decisions and `curation/expected_sha256.txt` follow from the recorded runs, and the chain copies each run's
    `tracking_statistics.csv` into outputs that the file lists.
  - **On a BFS from #848 on,** a re-made run is not expected to match `expected/tracked_*.sha256`. Compare its
    scores with the "main" values above. B7 cannot be re-made there.
  - **When comparing bytes on the pinned commits,** expect `tracking_graph.geff/.zattrs` to differ, for the
    reasons given under "Tracking repeats exactly", and `tracking_statistics.csv` to match only with a GPU
    visible.
- **Where the 2026-12-05 runs are.** The workstation folder `D:\BFS_tracking_fix_paper_check_20261205`, which is
  not archived: `fig6_drift\out\run_matrix.md` (every run and its comparison with the record and with main),
  `fig6_drift\out\scores_record_vs_main.md`, `fig6_drift\out\plandiff_B4_record_vs_main.txt` (the corrective
  plans), `fig6_drift\out\patches\main_revert_848_gap_closing_hunk.diff` and `fig6\out\SUMMARY.md` (the nine runs
  on main, v23's two arms among them).

## The fine-tuned model

`liberali_cpsam_v5_epoch_0070` (sha256 `776da4af1d57038599f077222604cdbf2c54ccc3b94d1906fa134bff3bc3bc6f`) is
Cellpose-SAM fine-tuned on `train_v5`: 18 whole hand-corrected frames (T14 T20 T42 T60 T100 T130 T140 T200 T222
T250 T261 T316 T323 T350 T411 T420 T467 T504, 576 nuclei, 67 dividing), T100 held out as the test volume. It was
trained with `bfs train` at BFS `8b79cdcfb` (branch `fix/train-min-masks`, merged as `9c11b3cab`, #836):

```bash
python -m bfs2.cli train <train_v5> --output-dir <out> --base-model cpsam --model-name liberali_cpsam_v5 \
  --anisotropy 7.6923 --voxel-z-um 2.0 --planes YX,YZ,XZ --frac-xy 0.5 --frac-yz 0.25 --frac-xz 0.25 \
  --total-slices 2000 --min-objects-per-slice 2 --n-epochs 100 --save-every 5 --test-split 0.06 --seed 21
```

and stopped at the epoch-70 checkpoint (Cellpose's learning rate halves every 5 epochs from epoch 50, so asking
for 100 epochs keeps that schedule). GPU training is not bit-reproducible, so a retrained model differs; use the
shipped weights to reproduce the figure. Because the training frames include T316, T323 and T350, divisions born
within 2 frames of them are left out of the held-out score (T273–T400).

## Ground truth

- **Gold divisions** (`gold_v7_divisions.json` = the review tool's `gold/divisions.json` plus one reviewed division,
  P84 T392): every division T13–T400 clicked by hand in napari as a mother and two daughters (z, y, x in pixels).
  Of the 52, 27 fall in T13–T272 and 25 in T273–T400; 10 of those are born within 2 frames of a fine-tuning frame,
  so 15 are scored as held out. v7 adds the T259 -> T260 division found by the T260 review (fix10).
- **Founder reference** (`founder_reference.json`): the curated founder of every nucleus at T300, after two review
  rounds in which the reviewer resolved, from the images and the gold masks, every point where the fine-tuned
  tracking and the curated tree disagreed (`run_right_overrides`, 14 corrections; `pending_user_check` empty).
- **Gold masks** (`goldmask_fix10`): T12–T262 painted by hand starting from the denoised fine-tuned masks, written by
  `final_sweep/tools/write_gold_masks.py` from every saved paint. fix10 is the T260 repair: a daughter of the
  T259 -> T260 division had stayed merged with its mother, and two interphase masks took the corrected labels
  (only T260–T262 differ from fix8). Where a nucleus was not repainted its boundary is that arm's, which is why
  panel c reports detection and leaves overlap (SEG) to the supplementary tables.
- **Gold lineage** (built by `03f_gold_lineage.py`, not hand-edited): the gold masks linked frame to frame, with the
  gold divisions as the only mother-daughter links. Every link the rule could have made differently is listed in
  `data/gold_lineage_flags.csv`; in v9 the only ones left are the painter's cosmetic relabels, which the overlap
  follows. In panel e it continues after T262, shaded, with the BFS denoised tracking of the gold nuclei it matches
  there, as a display-only reference.
- **Curated reference lineage** (`B4_op/lineage_edits/final`): built from stock-model denoised BFS tracking
  plus the reviewer's answers (`curation/README.md`). `setup_work.py` and `projects/` re-make the stock-model runs it
  starts from, and `expected/` holds their hashes (`hash.log` is the hashing run). The tracking runs match those
  hashes only on BFS main from `d41ef7154` to `a16db1a7d`. Even there `tracking_graph.geff/.zattrs` differs, and
  `tracking_statistics.csv` matches only with a GPU visible
  ([The stock-model tracking runs](#the-stock-model-tracking-runs-which-bfs-re-makes-them)). It is not independent
  of BFS. No main panel scores against it; it remains in the supplementary tables, gives the four T7 founder
  identities, and draws the shared T1–T7 display context.
