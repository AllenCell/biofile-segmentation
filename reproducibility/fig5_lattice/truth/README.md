# Figure 5 lattice truth

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

Everything here is tracker-independent: curator verdicts, the positions they refer to, and the
reference windows derived from the completed review. Truth rows are matched to any tracking
output by **position and time**, never by track id. Copies were verified byte-identical to their
origin (`cmp`) and to the bfs-paper-figures bundle `data/lattice_tracking_2026-10-06/`
(`source_index.json` hashes).

| File | sha256 | Origin | What it encodes |
|---|---|---|---|
| `annotations/ANNOTATE_*.csv` (17 files) | see below | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Lattice_20260626_AICS61_H2B_2.34_3.13/testing/` | The curator's napari verdict sheets. They are the evidence behind every REAL/FALSE/BEADS/SAME_ID row and the 17 follow-up checks. They are not read by the scorers. |
| `g_score_source.txt` | `a346cf3f…915405c` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/work/combined/g_score.py`, verbatim | The original scorer. Its literal REAL (52 division windows, 47 distinct events), FALSE (13 non-division windows), BEADS (19) and SAME_ID (4) lists are the "original" curated checks. The figure build parses its REAL/FALSE literals with `ast` and never executes it. |
| `curated_checks.json` | `cf4a303f…ee99b7` | `score/freeze_truth.py` from the file above + `testing\REVIEW2_FULL` + `testing\FOLLOWUP3_FULL` | The same truth as data. The 17 follow-up checks are resolved once to µm positions, so scoring no longer reads F:. `score/g_score.py` with this file reproduces `score.json` (pr777_lattice) and `hoct_score.json` exactly. |
| `partial_ctc/events.json` | `7c064adf…a831` | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/ctc_gt_partial/events.json` (= bundle `latest_partial_ctc/events.json`) | The 39-division + 3-identity partial CTC reference: mother and daughter marker centroids and 9 dropped candidates with reasons. `score/build_partial_gt.py` rebuilds the TRA masks from it. |
| `partial_ctc/man_track.txt` | `ffc12214…fc414` | `…\ctc_gt_partial\TRA\man_track.txt` | The CTC lineage of that reference: 120 GT tracks. |
| `joint_reference_windows.csv` | `35973d22…ec31` | `compute_fig5_numbers.py --mode figure --write-frozen-truth` on the published inputs | The frozen joint reference of panels B/C/E. It has 106 confirmed division events (105 BFS-confirmed + HOCT T120 parent110) and 89 non-division windows (13 literal FALSE + 1 BFS-rejected T278 parent347 + 75 HOCT author-rejected calls), each with an earliest/latest birth frame and a centroid in voxels. Identical to the v33 build's `joint_reference_windows.csv`. |
| `apoptosis_events.csv` | `9c74ef98…f39e1` | the same command | The two confirmed apoptotic cells, BFS218 and BFS219, daughters of the T161 parent207 division. The census applies each loss at the first absent frame, T176 and T179. |
| `acquisition_params.json` | `3b3376f2…fd2cc` | `testing\validate_2pass_params.json` | The frame interval (5 min) that the census time axis uses. |
| `published_fig5_numbers.csv` | `6e43236d…9966` | Typed from the v33 legend (`figure_5.py` docstring) and the bundle README | The 92 published numbers that `verify_numbers.py` checks, each with its source. |

Annotation sheets (sha256): DIVISION_RECOVERY `9a8998ad…`, FINAL `68423951…`, FINAL_v2 `a0169aa7…`,
FINAL_v3 and FINAL_v3_verdicts `1dc27c1e…` (identical bytes), FINAL_v4 `e6160981…`, FOLLOWUP3
`dbc3046a…`, GUARDED `1c86d148…`, NEW_DIVISIONS `4fb417fd…`, RECOVERY_FINAL `d7924179…`,
REVIEW_CORRECT `4050fef4…`, SCRIPTCHECK_2PASS `949b5fcd…`, SPECKS `8176ac7b…`, SPLIT_REVIEW
`34ccfbc6…`, UNEXPLAINED_37 `7c7685e9…`, VALIDATE_FULL_3PASS `cf287d00…`, parentless_subset
`9f115141…`.

**Limits.** The positive references were chosen from tracker proposals (BFS predictions plus
HOCT-only proposals). They show nothing about divisions that both trackers missed. They are not
an exhaustive movie census. Development annotations informed tracker tuning, so these are not
held-out tests.
