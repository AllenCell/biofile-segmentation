# Supplementary Tables S1–S5: how they are built and where their numbers come from

**Builder.** bfs-paper-figures PR #8 (`docs/manuscript-review-sync`, head `958e372ae927`):
`src/bfs_figures/workflows/production/build_supp_tables.py` (`bfs-figures build-supp-tables`).
PR #8 merged on 2026-10-28 as `915f840`. Everything below up to the status section describes its head as of
2026-10-27. Since then the score tables behind S1 and S2 were regenerated and the S1 `training` text was corrected.
S4 now carries the October single-stack controls and the 1.06-teravoxel point, and 8 more columns. Figures `main`
(`b9e05d5`) and BFS main `1f79d49aa` are covered in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

- One call writes `table_S1.csv` … `table_S4.csv`, `supplementary_tables.md` and `supplementary_tables.xlsx`
  into `results/supp_tables/`.
- The published copies are in `figures/`.
- Every table is a pure function of committed files under `data/`. No table reads F:, D: or a GPU.

**Table S4** (throughput and scaling) is built by the same command, and its tier-1 hash is checked below.
Its sources (`performance/`, the tracking/segmentation scaling points, `tracking_ooc_2026-10-22`,
`tracking_fresh_2026-10-24`, `trt_reproducibility_2026-10-22`) are documented by the performance group's
guide, not here.

| Table | Title (`TITLES`) | Rows | Built from |
|---|---|---|---|
| S1 | Matched segmentation evaluation context, related to Figures 2 and 3 | 8 | `figure{2,3}_reference_options_2026-09-23/matched_cpdino/stack_scores.csv` |
| S2 | Per-scene model and preprocessing scores, related to Figures 2 to 4 | 1,600 | the same two files plus `figure4_ablation_2026-09-23/stack_scores.csv` |
| S3 | Reviewed tracking metrics and endpoint accounting, related to Figure 5 | 5 | `lattice_tracking_2026-10-06/{rejoin_fix_full_2026-10-22, merge_fix_full_2026-10-21, review_update_2026-10-21}/…` |
| S4 | Throughput and scaling measurements, related to Figures 1 and 5 | 238 | see the performance group's guide |
| S5 | BFS2 capabilities and the evidence provided in this study, related to Figure 1 | 24 | `table_s5/capabilities.csv` (curated; [below](#table-s5-capabilities)) |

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
| Tables S1–S5 | `bfs-figures build-supp-tables`, 1 s (writes `figures/table_S*.csv`, `supplementary_tables.md` and `.xlsx`); with the comparison: `verification/tier1.sh` | `rebuild_from_run.py` rebuilds Tables S1–S4 when a staged dataset they read changes | from their figures |
| Table S1 | as above | from Figures 2 and 3 ([Figure 2](../fig2_h2b/README.md#regenerate-three-tiers), [Figure 3](../fig3_caax/README.md#regenerate-three-tiers)) | from Figures 2 and 3 |
| Table S2 | as above | from Figures 2–4 | from Figures 2–4 |
| Table S3 | as above | `verification/s3_rescore.sh` (CPU); the rejoin-fix row through the `figure_5` stager ([Figure 5](../fig5_lattice/README.md#regenerate-three-tiers)) | from Figure 5 |
| Table S4 | as above | from S8–S10 ([performance](../performance/README.md#regenerate-three-tiers)) | from S8–S10 |
| Table S5 | as above | **None: a curated table** ([below](#table-s5-capabilities)) | none |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/table_S1.csv` | `5000b05e17ecd7a3d5ff8ac3cd68bf3fe6c46bb12d79594f166ecec8c31c9e6b` |
| `figures/table_S2.csv` | `6119bebede06323246939597e475f4e8ab1d04295d373275fd0e430da62d03bf` |
| `figures/table_S3.csv` | `82f09b98507cc0b7eb3d3f18c1f39110dbd09899bda5cf89b063b5e0d40eed68` |
| `figures/table_S4.csv` | `0da2eb1297402a09eb65cc1501e516b8a60331e70cdc802b489091a2555a1c12` |
| `figures/table_S5.csv` | `09a16a217b35dcdb7a04a85bd07655c6437d329bc4ed6119f01d946993843582` |
| `figures/supplementary_tables.md` | `0265a50ce55e3cf7c60034a080581affb1e01f193558b473a1399db9417a7b3e` |

## Table S5: capabilities

Table S5 is a curated table, not a computed one. It lists each BFS2 capability with what it lets a user do, the
evidence this study provides (benchmarked, demonstrated or available) and where that evidence is. Its source,
`data/table_s5/capabilities.csv` (24 rows), is committed in the figures repository (unchanged since `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`)
and transcribed from the final manuscript's Table S5. `bfs-figures build-supp-tables` (`table_s5` in
`build_supp_tables.py`) reads it as text and writes it unchanged into `figures/table_S5.csv`,
`supplementary_tables.md` and the `S5` sheet of `supplementary_tables.xlsx`. No BFS run or archived input feeds it,
so it has no tier 2 or tier 3: to change it, edit the CSV with the manuscript and rebuild. The table was added when
the figures repository was rebuilt in its current form; earlier builders (PR #8, figures `main` up to `a792b44`)
wrote S1–S4 only, which is what the rest of this guide describes.

## Tier 1: rebuild from the frozen data

```bash
cd "$FIGREPO"                     # at $FIGREPO_COMMIT
uv sync --frozen --extra images
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures build-supp-tables
# or, with the comparison:
FIGREPO=$PWD [PUBLISHED=<figures dir>] bash <BFS checkout>/reproducibility/tables/verification/tier1.sh
```

The tables do not need the `images` extra, but a plain `uv sync --frozen` uninstalls scikit-image, which the
Figure 1–4, S2–S6 and graphical-abstract builds in the same checkout need. The build gave the same bytes both ways
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/tier1.out` holds the run with the extra). It takes about 2 s on CPU.

| Output | Published sha256 (PR #8 head, 2026-10-27) | Rebuild |
|---|---|---|
| `table_S1.csv` | `9d11cf58205277f10de8f331914f34706fd715e63e2187a5514b70e0b4c91733` | byte-identical |
| `table_S2.csv` | `14dc016d4e13deab0e2437314416923d75f32bc4b748e9fba09681c4fe00f82a` | byte-identical |
| `table_S3.csv` | `ae60efee5f21bd70b4fff07d4f87972fa192c80da97cd4d74817956efe153996` | byte-identical |
| `table_S4.csv` | `c8769ca5da327d9ac614094df3b02783641a2dc2cef6d08184dccfac5f39f665` | byte-identical |
| `supplementary_tables.md` | `520c6b083713b43df00fd033aca48af96d57cb878fa67b92cf05dd1a9370f68f` | byte-identical |
| `supplementary_tables.xlsx` | `432d62de6e1505d795daeb3a7b410d581c23941dc9abda14f243c746faa08041` | **different bytes on every build, identical content** |

The workbook differs because openpyxl writes the build time into `docProps/core.xml`
(`dcterms:created` / `dcterms:modified`) and dates every zip entry. All 11 other members, including the four
sheet XMLs, are byte-identical. `verification/xlsx_compare.py` checks this member by member.

## Tiers 2 and 3: from raw data to the frozen inputs

### Tables S1 and S2: the matched benchmarks and the ablation

The three `stack_scores.csv` files are byte copies of the run-folder tables on F:. The tier-2 chain behind
each one (inputs, environments, pinned CSVs, masks, scoring) is documented by PR #841's guides:

| Frozen input | sha256 | Run-folder copy (equal) | Guide |
|---|---|---|---|
| `figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv` (400 rows) | `93fa47e27fbb0bdfeb61a8fb1d3605c2d8fd4e523b954695d242e96289e60e0e` | `F:\BFS_figure2_reference_options_20260923\tables\stack_scores.csv` | [`../fig2_h2b/`](../fig2_h2b/README.md) |
| `figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv` (400 rows) | `2516dfdd831d2a026e916fed2040f800734029b0e63fdec08820c808ffda2f48` | `F:\BFS_figure3_reference_options_20260923\tables\stack_scores.csv` | [`../fig3_caax/`](../fig3_caax/README.md) |
| `figure4_ablation_2026-09-23/stack_scores.csv` (800 rows) | `12a7ccaec9ec140e5159856fe7da93d175e5b6668d90bd4faccc1400a185f196` | `F:\BFS_figure4_ablation_20260923\tables\stack_scores.csv` | [`../fig4_ablation/`](../fig4_ablation/README.md) |

The same sha256 values appear in the Figure 2 guide (`stack_scores.csv`) and in the Figure 4 check
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig4_ablation/verification/runs_2026-10-27/a6.out`. The Figure 3 guide says its tables equal F:.
Re-checked here: all three are equal to F:.

These are the September tables of PR #8. On figures `main` all three were replaced on 2026-10-29/30 by the
regeneration on BFS main `defadd9e6` (figures #17; [`../regen_main/README.md`](../regen_main/README.md#results-of-the-republish-run)),
so `verification/tables_check.py` section 1 describes PR #8's head, not `main`
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).

**Table S1.** For each figure × irradiance × input, the builder drops restored cpdino (the self-reference),
averages AP@0.5 over the 25 scenes for each of the other three models, and reports the minimum and maximum
of those three means. The `reference`, `interpretation` and `training` columns are fixed strings in the
builder. They are not computed.

**Table S2.** It concatenates the three `stack_scores.csv`, adds an `experiment` column, drops every
`*_path` column (leaving the content hashes), and sorts by experiment, figure, power, model, input and stack.

### Table S3: five tracker rows on the AICS61 lattice series

Every Table S3 row is scored against the same reviewed windows (106 positive, 89 negative) in
`review_update_2026-10-21/corrected_reference_windows.csv`, under the same exclusion ledger. Figure 5 of
PR #8 shows **BFS rejoin fix** and **HOCT** (`shown_in_figure_5`; `library/lattice_rejoin_figure.py`
reads `CURRENT = "rejoin_fix_full_2026-10-22"`).

| Row | Tracking output (sha256 of `tracking_data.json`) | Made by | Scored by | Documented in |
|---|---|---|---|---|
| BFS original | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0/tracking_data.json` (`e89811f9…`; frozen as `lattice_tracking_2026-10-06/tracking_data.json.gz`) | BFS `96dde40f8`, two-pass, on the published masks | `lattice_rerun_review.corrected_comparison` | [`../fig5_lattice/`](../fig5_lattice/README.md) |
| HOCT | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/beadfilt/hoct/stitched_with_metadata_S0/tracking_data.json` (`6a761e3c…`; frozen as `hoct_tracking_data.json.gz`) | HOCT, bead-filtered, on the published masks | same | [`../fig5_lattice/`](../fig5_lattice/README.md) |
| BFS rerun | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/stitched_with_metadata_S0/tracking_data.json` (`1f05b908…`; frozen as `review_update_2026-10-21/rerun_tracking_data.json.gz`) | BFS **2.37.2**, re-segmented and tracked in WSL on 2026-10-21. The receipts record `git_commit: null`; tag `v2.37.2` is `3775e399a`. | same | here only |
| BFS merge fix | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_terminal_merge_fix_20261021/tracked/stitched_with_metadata_S0/tracking_data.json` (`ff9eb361…`) | BFS **`14a93ff8b`**, on the 200 BFS-rerun masks, in 4,225.6 s | `scripts/compare_tracking_merge_fix.py` | here, and `merge_fix_full_2026-10-21/README.md` |
| BFS rejoin fix | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022_v2/tracked/stitched_with_metadata_S0/tracking_data.json` (`f662bd0d…`) | BFS **`8ec5ffe75`**, on the same masks, in 1,713.4 s | `compare_tracking_merge_fix.py --baseline-metrics merge_fix_full_2026-10-21/comparison_metrics.csv` | here, and `rejoin_fix_full_2026-10-22/README.md` |

**`D:\BFS_tracking_figure` has moved.** The paths in this section were on D: until November 2026 and are now
given at the VAST folder `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure`;
`/mnt/d/BFS_tracking_figure` no longer exists. `D:\BFS_repro_main_20261111\_inputs\fetch.sh` records the move. Its
2026-11-11 robocopy of the parts the Table S3 reruns read is in `D:\BFS_repro_main_20261111\_inputs\BFS_tracking_figure\`.
The 200 masks there and the pinned CSVs at VAST still match their receipts
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).

**The two fix runs.** Each folder in the figures repo keeps three things:

- the script that was executed (`run_tracking.py.txt`, byte-equal to the copy on D:);
- `resolved_request.json`, byte-equal to D:;
- `run_receipt.json`.

Each receipt lists 200 input masks with sha256, the source CSV and the overrides:

- **Input masks.** All 400 hashes match the files in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0/`.
- **Source CSV.** `rerun_2.37.2_dualgpu\configs\processing_parameters.csv`, sha256 `d37e9915be0537eb…`,
  equal on D:.
- **Overrides.** Intensity and bead images from
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0`,
  GPU 0, one slot.

The script asserts `bfs2.__file__` and the commit, and copies the masks before tracking. It runs
`params_to_tracking_request` → `bfs2.api.run_tracking`. It needs a GPU and was not re-run here.

**Code.** `14a93ff8b` and `8ec5ffe75` are **not on `origin/main`**. They were on
`fix/tracked-mask-lineage-consistency`, which was deleted on GitHub after PR #842 merged; both are still commits
of PR #842, and since 2026-10-27 each is the head of a public branch, `archive/fig5-tableS3-14a93ff8b` and
`archive/fig5-tableS3-8ec5ffe75` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/s3_code_public.out`). PR #842 merged as squash `2f8bea617`, and
the bfs2 tree there differs from `8ec5ffe75` in `bfs2/tracking/orchestrator.py` (25 insertions, 13 deletions).
Main has not been shown to reproduce the rejoin-fix tracking (open issue 2; as of 2026-10-27). Since then it was
rerun on main `df2b8ce56` and `1f79d49aa`, which give one JSON that differs from it in one Table S3 column
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).

**Re-scoring (CPU).** Both fix runs were re-scored from their D: JSON with the figures repo's scorer:

```bash
FIGREPO=<figures checkout at FIGREPO_COMMIT> OUT=<new empty dir> bash <BFS repo>/reproducibility/tables/verification/s3_rescore.sh
cd <figures repo> && CUDA_VISIBLE_DEVICES="" uv run --frozen python \
    <BFS repo>/reproducibility/tables/verification/s3_review_update.py
```

- **`s3_rescore.sh`** runs `compare_tracking_merge_fix.py` once per run. Every output file comes out
  byte-identical to the frozen folder: metrics, census, accounting, event matches, daughter audit, exclusion
  transfer, track correspondence, terminal-merge candidates, unreviewed divisions and the comparison receipt.
  The `.json.gz` copy is identical after decompression.
- **`s3_review_update.py`** recomputes `review_update_2026-10-21/` for the BFS original, BFS rerun and HOCT
  rows. It uses the library chain the figures repo's own test uses (`load_tables` →
  `completed_review_tables` → `joint_review_tables` → `corrected_comparison`). All 8 tables come out
  byte-identical.

**Manual inputs.** The reviewed windows, verdicts and exclusions are human review records, not computed
values.

- `review_update_2026-10-21/annotations.csv` holds the author's 21 October three-case napari review,
  verbatim according to its README.
- `full_annotation_table.csv` carries the 358 earlier BFS/HOCT rows.
- Who made the earlier reviews is set out in the Figure 5 guide ("Who made the manual inputs").

## Expected numbers

These are the numbers of PR #8's head (2026-10-27). The regenerated Table S1 on figures `main` is in the
[status section](#status-on-bfs-main-1f79d49aa-2026-11-12). S2 and S3 have the same shape there.

**Table S1.** AP@0.5 range over the three non-reference models, 25 scenes each. The values equal the
per-model means in the Figure 2 and Figure 3 guides.

| Figure | Irradiance | Raw | Restored |
|---|---|---|---|
| 2 (H2B nuclei) | high | 0.727396–0.833166 | 0.960204–0.967019 |
| 2 | low | 0.170868–0.547964 | 0.949563–0.969438 |
| 3 (CAAX/H2B cells) | high | 0.895675–0.898425 | 0.966212–0.972065 |
| 3 | low | 0.821187–0.834176 | 0.951787–0.962215 |

**Table S2.** 1,600 rows: 400 for Figure 2, 400 for Figure 3 and 800 for Figure 4.

**Table S3.**

| Tracker | TP / FN / FP / TN | F1 | Track IDs | Final cells | In Fig 5 |
|---|---|---|---|---|---|
| BFS original | 105 / 1 / 1 / 88 | 0.990566 | 351 | 233 | no |
| BFS rerun | 105 / 1 / 1 / 88 | 0.990566 | 353 | 233 | no |
| HOCT | 75 / 31 / 82 / 7 | 0.570342 | 477 | 234 | yes |
| BFS merge fix | 106 / 0 / 1 / 88 | 0.995305 | 353 | 233 | no |
| BFS rejoin fix | 106 / 0 / 1 / 88 | 0.995305 | 354 | 233 | yes |

Every row satisfies initial cells (131) + predicted divisions + later parentless starts − ends without
children = final cells. The builder asserts this identity.

## Bit-exact vs tolerance-equal

| Step | Status | Evidence |
|---|---|---|
| Tables S1–S4 CSV and markdown from the frozen data | **Byte-identical** | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/tier1.out` |
| Workbook | **Content-identical**: 11/12 zip members byte-identical; `docProps/core.xml` differs only in its two timestamps | `tier1.out`, `xlsx_compare.py` |
| S1 and S2 recomputed without the builder's code | **Equal** (S1 within 5e-7 of the printed values; S2 frame-equal after sorting) | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/tables_check.out` |
| S1/S2 inputs against the F: run tables | **Byte-identical** (3/3) | `tables_check.out` |
| S3 fix-run scoring from the archived tracking JSON | **Byte-identical**, 11/11 files per run | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/s3_rescore.out` |
| S3 baseline-row scoring | **Byte-identical**, 8/8 tables | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/s3_review_update.out` |
| S3 tracked masks and parameters against the receipts | **400/400 mask hashes and both CSV hashes match** on D: | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/s3_inputs.out` |
| Tracking JSON regenerated from the masks (rerun, merge fix, rejoin fix) | **Not re-run** (needs a GPU) | — |
| 2.37.2 re-segmentation from raw | **Not re-run**, and not documented beyond the receipts on D: | — |

## Run it yourself: GUI and headless

- **Tables S1 and S2** are built from the Figure 2, 3 and 4 masks. Their BFS stages, CSVs and commands are in the
  "Run it yourself" sections of the [Figure 2](../fig2_h2b/README.md#run-it-yourself-gui-and-headless),
  [Figure 3](../fig3_caax/README.md#run-it-yourself-gui-and-headless) and
  [Figure 4](../fig4_ablation/README.md#run-it-yourself-gui-and-headless) guides.
- **Table S4** belongs to the performance guide.
- **Table S3**'s BFS rows are Figure 5's tracking runs. The [Figure 5 guide](../fig5_lattice/README.md#run-it-yourself-gui-and-headless)
  covers them in full. This guide pins the three CSVs behind its rows and checks them:

**Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31** (Table S3's BFS rows; the tracking reruns are
`republish_v5\tables3\`, archived in [`../regen_main/tables3/`](../regen_main/tables3/), compared in
[`../regen_main/MAIN_2_39_RERUNS.md`](../regen_main/MAIN_2_39_RERUNS.md#figure-5-and-table-s3)):

| Table S3 row | GUI (Track page) | Headless (`bfs batch`) | Beaker |
|---|---|---|---|
| BFS original | CPU-checked only (Track-page parity test on `df2b8ce56`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_df2b8ce56.out`) | **executed on GPU** (2026-10-31, `df2b8ce56`: `bfs batch --stages track` on the published masks, case `T3_4_original_pubmasks_main`) | not available (not planned) |
| BFS rerun | CPU-checked only (the CSV; parity test) | **executed on GPU**, track stage only (2026-10-31, `df2b8ce56`: `bfs batch --stages track` on its 2.37.2 masks, case `T3_3_rerun_track_main`). Its segment stage was not rerun. | not available (not planned) |
| BFS merge fix | CPU-checked only (parity test) | not available (the run is the script `run_tracking.py`; the script **executed on GPU** on `df2b8ce56` as `T3_2_merge_fix_main`, 2026-10-31) | not available (not planned) |
| BFS rejoin fix (Figure 5) | CPU-checked only (parity test) | CPU-checked only (the equivalent command below; not run). The script itself **executed on GPU** on `df2b8ce56` as `T3_1_rejoin_fix_main`, 2026-10-31. | **executed on GPU** (2026-10-31, image of `df2b8ce56`, `tableS3_rejoin_fix`). `tracking_data.json` byte-identical to `T3_1_rejoin_fix_main`, and all 200 tracked masks ([record](../regen_main/beaker/README.md)) |

- **One request on main.** On `df2b8ce56` the rejoin-fix, merge-fix and rerun cases give one identical tracking JSON.
  The rejoin-fix row differs from the published one in one column (`object_frame_observations` 36,992 → 36,990).
- **The control.** `8ec5ffe75` in today's environment reproduces the published Figure 5 JSON exactly.
- **Raw inputs.** The lattice stitched TIFF folder and the masks are on the local F: and D: drives; no `\\allen`,
  no public copy.

| Table S3 row | How it ran | Parameter CSV (`paper_params/tracking/`) | File list |
|---|---|---|---|
| BFS original | a tracking harness on the published masks; see the Figure 5 guide | — | — |
| HOCT | not BFS | — | — |
| BFS rerun | `bfs batch`, BFS 2.37.2, `--stages segment,track` (its `local_run.log`: "Stages: segment, track", output `/data/lattice_aics61_full`) | `rerun_2.37.2_dualgpu_processing_parameters.csv` (`d37e9915…`, byte copy) | `file_lists/lattice_filelist_full.csv` (TIFF folder, T100–T299) |
| BFS merge fix | **Script** `run_tracking.py` at `14a93ff8b`: the rerun CSV plus six overrides, then `params_to_tracking_request` → `bfs2.api.run_tracking` | `merge_fix_20261021_processing_parameters.csv` (the run's own CSV, CRLF→LF) | same |
| BFS rejoin fix (Figure 5) | the same script at `8ec5ffe75` | `rejoin_fix_20261022_v2_processing_parameters.csv` (CRLF→LF; byte-equal to the Figure 5 guide's `step3_processing_parameters.csv`) | same |

- **What the fix runs changed.** The merge-fix and rejoin-fix CSVs differ from the rerun CSV only in
  `track_bead_image_folder`, `track_intensity_image_folder`, `track_gpu_device(s)` and `track_gpu_auto_tune`. The
  merge-fix run read its images from a local copy, `/home/derekt/bfs_local/lattice_aics61_full/…`, that no longer
  exists; the rejoin-fix run read the F: folder. Set both image folders to wherever the images are.
- **The masks** the fix runs tracked are the 200 BFS-rerun masks in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0/`
  (all 400 receipt hashes match, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/s3_inputs.out`).
- **Headless equivalent of a fix run**, on a checkout of the archived commit, or on main. On main `df2b8ce56` and
  `1f79d49aa` it gives the tracking of the Figure 5 rerun, whose rejoin-fix row differs from the published one in one
  column ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)). `TF` is the `BFS_tracking_figure` folder: on VAST, or a
  copy of its `exp/rerun_2.37.2_dualgpu/` (it was `D:\BFS_tracking_figure` until 2026-11-09, then `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure` until 2026-12-02):

  ```bash
  cd <BFS checkout> && python -c "import bfs2; print(bfs2.__file__)"     # must be inside this checkout
  T=$PWD/reproducibility/fig2_h2b/verification/run_it_yourself; PP=$PWD/reproducibility/tables/paper_params
  P=<new project>; mkdir -p "$P/configs" "$P/segmented"
  TF=<BFS_tracking_figure folder>   # $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure, mounted or copied
  ln -s "$TF"/exp/rerun_2.37.2_dualgpu/segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows \
      "$P/segmented/"
  I=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0
  python3 -I $T/set_params.py $PP/tracking/rejoin_fix_20261022_v2_processing_parameters.csv \
      "$P/configs/processing_parameters.csv" project_root="$P" track_bead_image_folder="$I" track_intensity_image_folder="$I" \
      track_masks_folder=segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows
  python -m bfs2.cli batch "$P/configs/processing_parameters.csv" $PP/file_lists/lattice_filelist_full.csv \
      --stages track --output-dir "$P"
  ```

  On WSL, write the list's folder as `/mnt/f/…` (as the check below does). The CSVs leave `track_masks_folder`
  empty, so `bfs batch` would take the first `segmented/` subfolder that holds masks
  (`_resolve_tracking_masks_dir` in `bfs2/cli.py`); the command names it instead. `bfs batch` builds its tracking
  request with `params_to_tracking_request` (`bfs2/cli.py`), the adapter `run_tracking.py` called, but the script
  also copied and hash-checked the masks first, which `bfs batch` does not. This exact command was not run.
- **GUI equivalent.** The Track page with the same CSV, in a project whose `segmented/` holds those masks:
  follow the [Figure 2 guide](../fig2_h2b/README.md#gui) steps, then on **Track** untick **Skip if exists** and
  press **Save & Run Tracking**. The Track page builds the same `TrackingRequest` as `bfs batch`
  (`tests/test_ui/test_track_page_request_parity.py`, 12 passed on main `f30b1d277`,
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig2_h2b/verification/run_it_yourself/track_parity_pytest.out`,
  and 12 on `df2b8ce56`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/track_page_parity_df2b8ce56.out`).
  No GUI run of these CSVs was made.

**Validation** (`BFS=<BFS checkout> PY=<its python> WORK=<new folder> bash verification/run_it_yourself/check.sh`, run from this folder with the BFS main checkout and `~/miniforge3/envs/bfs2-trt11/bin/python`; `check.out`, exit 0; repeated on `df2b8ce56` on 2026-10-31 with the same findings, `check_df2b8ce56.out`): 4/4 pinned files equal their
sources; **5 `tune analyze` runs, 0 errors**. With the list as pinned (`F:\…`), the metadata check cannot open the
folder from WSL. With a copy that names `/mnt/f/…`, it read the 200-file stitched TIFF folder and reported
`[OK] No issues found` for the rerun CSV (`--stages segment,track`) and the rejoin-fix CSV (`--stages track`).
`check.sh` reads the sources at `D:\BFS_tracking_figure`, which has since moved (above). The 4/4 source check was
repeated against the VAST copies on 2026-11-12 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/main_1f79d49aa/sources_vast.out`); its `tune analyze`
step was not rerun on `1f79d49aa`.

### Beaker

The same CSVs and file lists as the headless route, run by `bfs batch` inside the image of BFS main `df2b8ce56`
(`derekt/bfs2-gpu-main-df2b8ce56`, `beaker_run.py`'s default on 2026-10-31; it now defaults to the latest release's
image, so pass `--image derekt/bfs2-gpu-main-df2b8ce56` to repeat this run exactly) through
[`../common/beaker_run.py`](../common/BEAKER.md). Since 2026-11-08 this run and the five Table S3 cases are also
queue routes (`tableS3_rejoin_fix`, `tableS3_cases`); they ran on the v2.40.0 image on 2026-11-10
([status](#status-on-bfs-main-1f79d49aa-2026-11-12)).
`plan` is a dry run. `run`, `status`, `fetch` and `clean` follow it as in [`../common/BEAKER.md`](../common/BEAKER.md#steps).
The command below ran unchanged on 2026-10-31 (workload `01M6A8HS0B7RPAG3VNSNMY4SWD`, 62 min on an L40S;
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/tableS3_rejoin_fix/` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/tableS3_rejoin_fix/commands.sh`)). Its
`tracking_data.json` is byte-identical to the workstation's run of the same case on `df2b8ce56`
(`T3_1_rejoin_fix_main`: 374 tracks, 38,143 detections), as are all 200 tracked masks. Only
`tracking_statistics.csv` differs, in float noise (`integrated_distance` ≤ 7.6e-5).

```bash
cd <BFS checkout>; B="python reproducibility/common/beaker_run.py"; PP=reproducibility/tables/paper_params
I=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/stitched_with_metadata_S0
M=FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows
TF=<BFS_tracking_figure folder>   # as in the headless route; /mnt/d/BFS_tracking_figure when this ran
$B plan <stage>/tableS3_rejoin_fix --run tableS3_rejoin_fix --stages track --allow-local \
    --params $PP/tracking/rejoin_fix_20261022_v2_processing_parameters.csv \
    --filelist $PP/file_lists/lattice_filelist_full.csv \
    --project-dir "$TF"/exp/rerun_2.37.2_dualgpu/segmented/$M=segmented/$M --upload "$I" \
    --set "track_bead_image_folder=$I" --set "track_intensity_image_folder=$I" --set "track_masks_folder=segmented/$M"
$B run <stage>/tableS3_rejoin_fix        # 52 GB uploaded
```

The image folder named in `--set` is uploaded, and the plan rewrites it to its `/data` path. The file list keeps
its `F:` folder, because a track-only run uses it only for the file name. Tables S1, S2 and S4 are computed from
existing tables and have no BFS run.

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For the tables: `tableS3_rejoin_fix` and `tableS3_cases` were collected (both post steps of `tableS3_cases` exited 1), and `fig4_rep_F3_sam_atten`'s `post.py final`, which builds Tables S1–S2, exited 1. Those results have not been compared in this guide yet.

BFS main is `1f79d49aa` (v2.41.0). No table runs BFS: each is a pure function of committed figures-repo data.
What BFS changes is that data:

- Tables S1 and S2 come from the Figure 2–4 masks.
- Table S3 comes from the Figure 5 tracking.
- Table S4 comes from S8–S10.

The sections above describe PR #8's head (2026-10-27) and, under *Run it yourself*, BFS main `df2b8ce56`
(2026-10-31). This section is the status on current main.

### What is published

| Output | figures `main` (`b9e05d5`) | #30 `feat/republish-current-main` (`5895d72`, open) | Built from |
|---|---|---|---|
| `table_S1.csv` (8 rows) | `5000b05e17ecd7a3…` | the same | The Figure 2/3 matched score tables regenerated on BFS main `defadd9e6` (figures #17; full rebuild `d1b396e`); the `training` text of `3590b76` |
| `table_S2.csv` (1,600 rows) | `6119bebede063232…` | the same | Those two and the Figure 4 ablation scores regenerated on `defadd9e6` (`2213d1b`) |
| `table_S3.csv` (5 rows) | `ae60efee5f21bd70…`, PR #8's | `82f09b98507cc0b7…` | `main`: the archived runs (rejoin fix `8ec5ffe75`, merge fix `14a93ff8b`, BFS rerun 2.37.2, BFS original `96dde40f8`, HOCT). #30: the same, except that the rejoin-fix row comes from the `1f79d49aa` rerun |
| `table_S4.csv` (238 rows) | `0da2eb1297402a09…` | the same | S8–S10 data: the October single-stack controls (#15), the 1.06-teravoxel point (#14), the `count_comparable` column (#18). Owned by the [performance guide](../performance/README.md) |
| `supplementary_tables.md` | `e08a4e3b3c98d269…` | `a9de8e8db76f48c0…` | the four tables |
| `supplementary_tables.xlsx` | `c03212133cadbd6c…` | `206187e9fb3b905b…` | the four tables; each sheet equals its CSV |

**Sources on `main`:**

- The three score tables are `e678bb5af6ef8d27…` (Figure 2), `80877f7196492d22…` (Figure 3) and
  `0b069e4a2fee79c4…` (Figure 4).
- Table S3's data, `data/lattice_tracking_2026-10-06/`, is PR #8's: `git diff 958e372ae927 origin/main` of it is
  empty.
- The scorer `scripts/compare_tracking_merge_fix.py` changed only by a guard for a null `children_ids`.

**Table S1 on `main`**, AP@0.5 range over the three non-reference models, 25 scenes each (the regenerated values; the
table under *Expected numbers* is PR #8's):

| Figure | Irradiance | Raw | Restored |
|---|---|---|---|
| 2 (H2B nuclei) | high | 0.656798–0.832494 | 0.957396–0.964894 |
| 2 | low | 0.007839–0.420067 | 0.948208–0.972720 |
| 3 (CAAX/H2B cells) | high | 0.898068–0.905483 | 0.972223–0.975701 |
| 3 | low | 0.836006–0.840238 | 0.966574–0.967972 |

Table S3 on `main` keeps PR #8's numbers. On #30 the rejoin-fix row's `object_frame_observations` is 36,990 instead
of 36,992; every other cell is the same.

### Reruns on main

**Table S3's tracking on `1f79d49aa` (2026-11-11)**, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5/`, the five cases of
[`../regen_main/tables3/`](../regen_main/tables3/), in `bfs2-t114` on GPU 0. The inputs are the 2026-11-11 robocopy of
the VAST `BFS_tracking_figure` (above).

- **The same answer as on `df2b8ce56`.** Every `tracking_data.json` is byte-identical to the 2026-10-31 run:
  - cases 1–3 (rejoin fix, merge fix, BFS rerun) are one JSON, `912eaaa7…`;
  - case 4 (BFS original, on its published masks) is `e18c98ab…`;
  - the control at `8ec5ffe75` is `f662bd0d…`, the published rejoin fix.

  `compare\differences.csv` is byte-identical to the archived `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/tables3/compare/differences.csv`.
- **The rows.**
  - **Rejoin fix:** 1 column differs (`object_frame_observations` 36,992 → 36,990). The 44 Figure 5 legend numbers
    are equal.
  - **Merge fix:** 4 columns differ.
  - **BFS rerun and BFS original:** 11 columns each (F1 0.990566 → 0.995305).
  - **HOCT** is not BFS.
- **Why three rows move.** On main the merge-fix and BFS-rerun requests give the rejoin fix's tracking (one JSON),
  and the BFS-original case is that same request on the published masks. Those three rows were made by older code,
  so main cannot remake them. 16 human-review items are listed as advisory: 7 each for cases 3 and 4, and 2 for
  case 2.
- **Republishing.** #30 replaces only the rejoin-fix row. The other three stay on their archived runs, because
  their review verdicts are keyed to those runs. Whether they stay so is flagged for a human.

**Beaker, v2.40.0 image (2026-11-10)** (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`, `posts\tableS3_*`):

- **`tableS3_rejoin_fix`** (workload `01M7296JGRV34R1175BVZR6E5G`, `bfs batch --stages track`). Its JSON is
  byte-identical to case 1 (`912eaaa7…`): 374 tracks, 38,143 detections, the same graph.
- **`tableS3_cases`** (`01M72E5P8T0TSH8G1FTB2X7RYS`). The five-case table equals the workstation's, cases 1–3 are
  one JSON, and the control reproduces the published JSON.
- **Its two posts "exited 1".**
  - Post 1 is `compare.py`, which exits 1 whenever it flags a difference; here those are the expected row
    differences.
  - Post 2 is the Figure 5 published-masks scoring, which reproduced 16 of 92 numbers (the HOCT rows came out NaN):
    a Figure 5 guide item.

**Tables S1, S2 and S4** have no BFS run of their own.

- **S1 and S2:** the Figure 2–4 masks were last regenerated on `defadd9e6` (figures #17). For segmentation that is
  `df2b8ce56` (`git diff --stat defadd9e6 df2b8ce56 -- bfs2/segmentation …` is empty), and no commit since changes
  the `3d_flows` segmentation those pins use.
- **S4:** its S10 A/B timing rows are being rerun on `1f79d49aa` now, by the S10 driver (not finished). S10 C, the
  TensorRT rebuild rows, ran only on Beaker v2.40.0 (`s10c_denoise`, `s10c_segment`, 2026-11-11). There the exact
  conditions changed 0 voxels, as published, and the fresh-engine counts differ, as expected on another GPU. S8 and
  S9 stand as spot checks on `df2b8ce56` (user decision, 2026-11-12). Details are in the performance guide.

### Can a commit since df2b8ce56 change these tables?

| Commit | Effect |
|---|---|
| #903 `f75a19f2c` (tracking: return stolen daughters, `track_reclaim_lag_frames`) | **None on Table S3:** the default is 0, and none of the three pins has the row. Measured: every Table S3 JSON on `1f79d49aa` is byte-identical to `df2b8ce56`'s |
| #879 `983639877` (2-D images through every stage) | None. On the Track page it passes the mask plane count to `resolve_track_z_scale`, which matters for 2-D masks only. S1/S2's masks are `3d_flows` |
| #882 `b1f202f0a` (stitch thresholds) | None: S1/S2's masks are `3d_flows`; the BFS rerun row's 2.37.2 segmentation is `3d_flows` too and was not rerun |
| #873 `a591df14a` (host-RAM budgets) | Not expected: it sizes relabel workers and slabs under a container limit. The v2.40.0 Beaker routes include it and give the same JSON |
| #900, #902, #872, #880 (preprocessing) | None: no table route reruns preprocessing. Table S3's routes track frozen masks and read frozen images; S1/S2's masks were segmented from the published stacks |
| #893, #897, #894 | None: features, classifier, an import wrapper |
| any of them, for S4 | the performance guide's question (S10's preprocessing steps) |

### Checks run on 2026-11-12 (CPU, read only)

| Check | Result | Record |
|---|---|---|
| Each published table against figures `main`'s own data, without the builder's code (`git show`, nothing checked out); the same on #30 | **0 failures on both.** S1 recomputes to 5e-7, and Figure 3's `training` text is the corrected one. S2 is the sorted concatenation, 400 / 400 / 800 rows. S3 is the metrics joined to the balance, and the identity holds on every row. Each S4 section's row count equals its source table's | `verification/main_1f79d49aa/tables_main_check.py` → `tables_main_check.out` |
| Each workbook sheet against its CSV, on `main` and #30 | 4/4 equal on both | `verification/main_1f79d49aa/xlsx_sheets.py` → `xlsx_sheets.out` |
| The three tracking pins against the registry of `1f79d49aa` | **3/3 pass.** All have 4 columns, and `migrate_params_csv` + `load_params_csv` accept them. Enum values are valid: `3d_flows`, `cell_by_nuclei`, `track_method=hybrid` (an accepted older spelling of `overlap`), `Black Ref + Attenuation + Denoised`. The unregistered rows `num_timepoints`, `preproc_output_folder`, `tp_start` and `tp_end` are kept and are read on main | `../supp_s1_labelfree/verification/main_1f79d49aa/pins_check.py` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/main_1f79d49aa/pins_check.out` |
| The four pinned files against their sources at the VAST location | 4/4 equal | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/main_1f79d49aa/sources_vast.out` |
| The 200 masks both fix runs tracked, at the 2026-11-11 copy, against both receipts | 400/400 match; source CSV `d37e9915…` | `verification/main_1f79d49aa/s3_inputs_relocated.py` → `s3_inputs_relocated.out` |
| The commands on `1f79d49aa` | `batch` with `--stages`, `--output-dir` and `--force` is defined on `CSVParityBFS2CLI`; `tune analyze` routes. The Track page still builds its request with `params_to_tracking_request`, the adapter `bfs batch` uses | `bfs2/cli_parity.py`, `bfs2/cli.py`, `bfs2/ui/streamlit_app/pages/track.py` at `1f79d49aa` |

### Routes

| Item | Route | Tier | Status | Evidence and reason |
|---|---|---|---|---|
| S1, S2, S3, S4, `.md`, `.xlsx` | Rebuild: `bfs-figures build-supp-tables`, or `FIGREPO=<checkout at main> bash verification/tier1.sh` | 1 | verified on main | #30's rebuild (figures `a7faaed`, 2026-11-12, BFS checkout `1f79d49aa`) rewrote the workbook and left S1, S2 and S4 byte-identical to `main`. The tables on `main` also recompute from `main`'s data (above). Not rebuilt here: a figure freeze is being discussed |
| S1, S2 | `verification/tables_check.py` (PR #8's tier 2) | 1 | fixed | It checks PR #8's September tables against F:, so on `main` its sections 1–2 no longer apply. Replaced on `main` by `tables_main_check.py` |
| S1 | From the Figure 2/3 masks | 2 | valid (static) | Masks regenerated on `defadd9e6`, which segments as `1f79d49aa` does (above). Routes and pins: the [Figure 2](../fig2_h2b/README.md) and [Figure 3](../fig3_caax/README.md) guides |
| S2 | From the Figure 2–4 masks | 2 | valid (static) | Same, plus the [Figure 4 guide](../fig4_ablation/README.md) |
| S1, S2 | From run folders: `stage_figure2_from_run.py` (figures `main`), `stage_fig3_from_run.py` and `stage_fig4_from_run.py` (#29), then `rebuild_from_run.py`, which rebuilds Tables S1–S4 when a staged dataset is read | 2 → 1 | valid (static) | Not run: a figure freeze is being discussed |
| S3 | Re-score the archived JSON (`verification/s3_rescore.sh`, `s3_review_update.py`, figures at `958e372`) | 1 | valid (static) | Byte-identical on 2026-10-27. On `main` the data are the same and the scorer differs by a null guard. Not rerun |
| S3 | Tracking by `run_tracking.py` (rejoin fix, merge fix) | 2 | verified on main | Cases 1–2 on `1f79d49aa`, 2026-11-11 (above) |
| S3 | Tracking by `bfs batch --stages track` (BFS rerun, BFS original; and the rejoin fix's headless equivalent above) | 2 | fixed | Cases 3–4 ran by `bfs batch` on `1f79d49aa`, 2026-11-11. The guide's rejoin-fix command named `/mnt/d/BFS_tracking_figure`, which is gone; it now takes `TF`. Its `bfs batch` equivalent ran on Beaker (`df2b8ce56`, v2.40.0) |
| S3 | GUI, Track page | 2 | valid (static) | Same adapter as `bfs batch` on `1f79d49aa`. The parity test passed 12/12 on `df2b8ce56` and was not rerun on `1f79d49aa`. No GUI run |
| S3 | Beaker, the guide's command | 2 | fixed | Same path fix (`TF`). Ran on 2026-10-31, image `df2b8ce56` |
| S3 | Beaker queue routes `tableS3_rejoin_fix`, `tableS3_cases` | 2 | fixed | Executed on v2.40.0 on 2026-11-10 (above). The routes named `/mnt/d/BFS_tracking_figure`, which no longer exists; they now read every input from VAST (`tableS3_cases` the rule E masks from the archived T3_4 case) and both plan cleanly on 2026-11-17 ([`regen_plan_all_2026-11-17.out`](../verification_2026-11-16/regen_plan_all_2026-11-17.out)). Not run again |
| S3 | The 2.37.2 re-segmentation behind the BFS rerun row | 2 | not available | Its container command is unrecorded (open issue 3). Its masks are archived on VAST, and every rerun tracks them |
| S3 | From a run folder: #29 `stage_fig5_from_run.py`, then `rebuild_from_run.py` | 2 → 1 | valid (static) | #30 used it on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5` for the rejoin-fix arm (`e2f44f3`). The merge-fix arm is optional and was left as published |
| S4 | Its data | 2 | valid (static) | See the performance guide. S10 A/B: the rerun on `1f79d49aa` is in progress. S10 C: Beaker v2.40.0 only. S8/S9: spot checks on `df2b8ce56`, which stand by user decision. Stagers: #29 `stage_s10_from_run.py`, `stage_s8_s9_from_run.py` |

### What remains

1. **Table S3's merge-fix, BFS-rerun and BFS-original rows** cannot be remade on main, because main gives them the
   Figure 5 run's tracking. They stay on their archived runs, which #30 keeps; that needs a human decision.
2. **Table S3 on `main` still reads 36,992.** The 36,990 row waits on #30 and on the figure-freeze decision.
3. **The two Table S3 queue routes** need their `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure` inputs repointed before they can run
   again.
4. **Not rerun on `1f79d49aa`,** until the GPU benchmark on this workstation finishes and the freeze is decided:
   the tier-1 rebuild, `s3_rescore.sh`, `s3_review_update.py`, `check.sh`'s `tune analyze` and the Track-page parity
   test.
5. **Table S4** follows S8–S10: S10 A/B is in progress, and S10 C has not been rerun on a main commit.

## Open issues

1. **The S1 `training` column misstates Figure 3.** It is a fixed string, "23 high-irradiance nuclear volumes
   supplied training slices; not fully held out", written on all eight rows.
   - For Figure 2 it is consistent with
     `…\H2B_3D_compare_models_200_epoch\_full\training_set.csv`, which lists 200 slices from 23 of the 25
     high-power volumes (S4 and S13 absent). The file sits in the checkpoints' training folder, but no
     training command ties it to those checkpoints.
   - For Figure 3 the cell models were fine-tuned on CAAX **cell** masks from 23 high-power scenes (all
     except S04 and S12), per the Figure 3 guide. That is a different scene set and not nuclear volumes.

   The wording needs an author decision.
   **Resolved on figures `main` (checked 2026-11-12):** `3590b76` (2026-10-28) gives each figure its own text. Figure 3's
   rows now read "23 high-irradiance cell volumes (all but S04 and S12) supplied training slices labelled with BFS cell
   masks; not fully held out" (`TRAINING` in the builder; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/tables/verification/main_1f79d49aa/tables_main_check.out`).
2. **The code behind the Figure 5 / Table S3 BFS row is not on main.** `14a93ff8b` and `8ec5ffe75` are in
   PR #842's history and on the public branches `archive/fig5-tableS3-*`; their original branch was deleted.
   `8ec5ffe75` is not identical to the merged PR #842. Whether `2f8bea617` or current main reproduces the
   rejoin-fix tracking is untested.
   **Update (2026-11-12):** it was tested on main `df2b8ce56` (2026-10-31) and `1f79d49aa` (2026-11-11). Main does not
   reproduce the published JSON: the rejoin-fix row differs in `object_frame_observations` (36,992 → 36,990), and
   `8ec5ffe75` in the same environment does reproduce it ([status](#status-on-bfs-main-1f79d49aa-2026-11-12)). The
   code behind the published row is still off main.
3. **The BFS 2.37.2 re-segmentation that feeds three S3 rows is documented only by its receipts and log.** Its
   receipts record `git_commit: null`. Its log (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/local_run.log`)
   shows a `bfs batch` run of `segment, track` over `/data/lattice_aics61_full`, a project path that is not on
   this workstation; the [Figure 5 guide](../fig5_lattice/README.md#run-it-yourself-gui-and-headless) records it
   as a container run. Its CSV and file list are pinned here (see "Run it yourself").
4. **Resolved:** the first version of this guide noted that the Figure 5 guide described only the earlier
   Figure 5 (`pr777_lattice`). It now has a section for PR #8's Figure 5, which plots "BFS rejoin fix"
   ([`../fig5_lattice/README.md`](../fig5_lattice/README.md#figure-5-in-bfs-paper-figures-pr-8-current)).
5. The rejoin-fix README records a first attempt on 22 October that was stopped and is not scored
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022`). It was not examined here.
