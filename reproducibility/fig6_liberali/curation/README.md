# Fig 6 curated lineage: from BFS tracking plus reviewer answers to `lineage_override.csv`

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

This folder rebuilds the curated lineage of the Liberali organoid (W1-P11 roi00, T1-T600) that Fig 6 scores
against. The lineage starts from BFS tracking runs and the curation decisions, and ends in
`sweeps/seg/B4_op/lineage_edits/final/`.

**The single source of truth for every curation decision is `liberali_curation_annotations.csv`.** It has one row
per decision or record, and every row says who made it and how it was recorded. It covers the reviewer's
napari-tool answers, comments and flags, the reviewer's chat answers that no tool saved, Claude's own hand edits and
progenitor graft, and Claude's encodings of reviewer answers. It also holds the decisions that are recorded but not
applied, such as P5.

Step 0 (`explode_annotations.py`) writes the per-step files the chain's scripts read from it. Every step is a script
in this folder, and one driver runs them all and checks every output against `expected_sha256.txt`.

## Run it

```bash
python run_curation.py --root WORK --link-from $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS2_Projects/Project_Liberali_Organoid --checks \
    --override-run $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/seg/B7_bfs_T1_600_override_resolved
```

- `--root WORK` is a new, empty folder. The driver refuses a folder that already holds outputs.
- `--link-from` points at a project that already holds the tracking runs: the original project, or a reproduction
  laid out by `../setup_work.py tracking --work WORK`. If you leave it out, WORK must already contain them. The
  driver links them as read-only symlinks, and no script writes through a link.
- `--checks` also rebuilds the two review queues the reviewer answered, and the M5 -> B2 answer carry-over.
  It adds about 4 minutes.
- `--override-run` checks that a BFS run made with `track_lineage_override_csv = lineage_override.csv` reproduces
  the lineage exactly. Give it the recorded B7 run, or one tracked on the pinned BFS (see [Inputs](#inputs)): a
  BFS from #848 on refuses this override.

The driver runs on CPU only and sets `CUDA_VISIBLE_DEVICES=`. The chain takes about 2 minutes, plus about 4 with
`--checks`. The last lines of the output say whether `lineage_override.csv` and every other output match the
published files. The exit status is 0 only if all of them do.

Python environment: the BFS2 env (numpy, pandas, tifffile, scipy, scikit-learn and matplotlib, plus geff for the
override check). Verified with the `bfs2-trt11` conda env on WSL: Python 3.13.16, pandas 3.0.6, numpy 2.5.4,
scikit-learn 1.9.1, matplotlib 3.11.2, tifffile 2026.9.20, scipy 1.18.1 and pyarrow 25.0.1. A different pandas,
scikit-learn or matplotlib may change CSV float formatting, the queue model or the PNG. If a hash then differs,
compare the tables by value before suspecting the chain.

## Inputs

| Input | Where it comes from |
|---|---|
| `liberali_curation_annotations.csv` | every curation decision (this folder) |
| `sweeps/seg/H4_minv100/tracked/` | BFS tracking run H4_minv100 (T7-T824) |
| `sweeps/seg/B2_bfs_mitotic_group/tracked/` | BFS tracking run B2 (T7-T824, `mouse_organoid` mitotic grouping) |
| `sweeps/seg/M5_mitofix/tracked/` | BFS tracking of the mitosis-corrected masks (`sweeps/mitofix/apply_range.py`). Used only by `--checks`. |
| `sweeps/seg/B4_bfs_T1_600/{tracked,segmented}/` | BFS tracking run B4 (T1-T600), the run the figure is built on |
| `sweeps/seg/G_seg_a/segmented/` | the v4 masks for T1-T6, on which the progenitor block was assigned |
| `sweeps/seg/H_trk7_v4/preprocessed/` | denoised C0 (only for `--checks`, the queue intensity features) |

Each tracking run's tracked output was re-run on BFS main on 2026-10-13 and came out byte-identical to the
original. Main on that date was `d41ef7154` (#830). The tracking projects are in `../projects/`.

**The tracking runs are pinned to that tracker (added 2026-12-05).** Current BFS main does not re-make them byte
for byte, and that is intended.

- **The pin.** The runs reproduce on BFS main from `d41ef7154` to `a16db1a7d` (2026-10-21, the last commit before
  #842). No file under `bfs2/tracking` changes between the two, and no release has this code: v2.37.2 is older
  than #830, and v2.38.0 already contains #842, #849 and #848. On 2026-12-05, B4 at `d41ef7154` and M5 at
  `a16db1a7d` again wrote the recorded tracked masks and `tracking_data.json` byte for byte. Two other files of
  a tracked folder can differ even there. `tracking_graph.geff/.zattrs` is expected to differ, and no step reads
  it. `tracking_statistics.csv` had the recorded bytes only with a GPU visible (checked on B4); on the CPU two
  of its columns differ in their last digits. Steps 2, 5 and 9 copy that file's rows into the viewer projects
  that `expected_sha256.txt` lists, so re-make the runs with a GPU visible. The chain was not run on CPU-made
  runs.
- **What changed.** From #848 (`60d807851`, 2026-10-28, first released in v2.38.0) gap closing no longer extends a
  track past its own division. Commits between `a16db1a7d` and #848, most likely #842 and #849, add a smaller
  difference in later frames (M5: T777–T824). On main `8a67368df`, 311 of B4's 600 tracked masks, 222 of H4's
  818, 313 of B2's 818 and 495 of M5's 818 equal the records, and each run has 3 to 6 more tracks. Scored against
  the gold annotation the differences are small and go both ways: TRA moves by at most 0.0001 and the division
  F1 over T13–T272 rises in all four runs, while BC(2), the held-out division F1 and the founder counts move by
  one event or a few nuclei, up or down.
- **What this chain needs.** The recorded runs (`--link-from` the project above), or runs re-made on a commit of
  the pin. The decisions in `liberali_curation_annotations.csv` name H4, M5 and B2 track ids (`id_space`), and
  on main those ids no longer denote the same tracks: of the 761 track ids that H4's record and its run on main
  share, 51 keep their detections and parent (277 of 803 in B2, 337 of 729 in M5). Every hash in
  `expected_sha256.txt` follows from the recorded runs. The chain was not run on runs tracked on a newer BFS.
- **The override run.** B7 cannot be made on a BFS from #848 on: BFS refuses `lineage_override.csv` there, because
  five of its rows name detections the newer run does not have, and keeps the run's own tracking. Use the
  recorded B7 run, or track it on the pin.

The measurements, the commits and the reason for the refusal are in
[`../README.md`](../README.md#the-stock-model-tracking-runs-which-bfs-re-makes-them).

Other files:
- `SOURCE_SHA256.txt` records the sha256 of every original decision file, as it was in the project (`orig`), and of
  its LF copy (`lf`). Step 0 must reproduce the `lf` copies byte for byte.
- `context/question_sheets/` holds the question sheets the reviewer answered. They are derived files, kept for
  reading. Each answer's question text is also in the CSV's `question_text`.

## The annotations CSV

### Rows

| kind | step | rows | what it is |
|---|---|---|---|
| `edit` | 1, 3 | 23 | hand edits on H4 (`H4_minv100/lineage_edits/edits.csv`) |
| `graft` | 2 | 8 | the T1-T6 progenitor block: one row per T1-T6 detection |
| `answer` | 3, 6 | 72 | queue answers (M5, B2, origins rounds) and the reviewer's chat answers to Q1-Q4 |
| `override` | 3 | 5 | `answer_overrides.csv`: answers read from the reviewer's comments |
| `open_point_edit` | 6 | 41 | the edits that resolve the open points, D26, O2/O3 and P1-P4, in order |
| `note` | none | 84 | the reviewer's comments, both in the tool and in chat |
| `seg_flag` | none | 11 | segmentation flags (merge groups, fragment) |
| `scope` | none | 3 | the reviewer's scope statements in chat (T7 founders, annotate to T600, mouse-specific tracking) |

Rows by who made them:

| annotator | answer | edit | graft | note | open_point_edit | override | scope | seg_flag | total |
|---|---|---|---|---|---|---|---|---|---|
| reviewer, napari review tool | 54 | | | 59 | | | | 6 | 119 |
| reviewer, napari tool on M5, carried to B2 by `transfer_answers.py` | 13 | | | 22 | | | | 5 | 40 |
| reviewer, chat message | 5 | | | 3 | | | 3 | | 11 |
| Claude, own curation judgment, not reviewer-verified | | 23 | 8 | | | | | | 31 |
| Claude, encoding of a reviewer answer | | | | | 40 | 5 | | | 45 |
| Claude, inference from reviewer answers (D26) | | | | | 1 | | | | 1 |

`applied`: 145 rows yes, 92 no-context, 5 no-superseded, 4 no-skipped and 1 no-pending (P5).

### Provenance findings

- **The 23 H4 edits are Claude's.** Claude wrote `edits.csv` from its own inspection of the C0/C1 images and track
  volumes: rows 1-12 on 2026-10-11T23:15Z and rows 13-23 at 2026-10-12T00:19Z. It reported them to the reviewer as
  its verified links. The review launcher built for them (`review_lineage.bat`) never produced a verdicts file, so
  no reviewer verdict exists.
- **The T1-T6 progenitor graft is Claude's.** Claude assigned it from the C0/C1 images on 2026-10-12 around 03:00Z
  and announced it in chat at 03:07Z. The reviewer did not verify it. One point is unresolved: which T3 daughter
  mothers which T6 pair. It used to be `T6_TO_FOUNDER` and the P/X/Y constants in `build_viewer_project.py`. It is
  now 8 `graft` rows, and the script reads them.
- **D26, `merge_track(100125, 100079)` (129 continues 103), is Claude's inference.** It combines two reviewer answers
  on B2: orphan 26, "merged in t336 103 26", and the 125 answer, "125 and 126 daughers of parent mitotic 26". Claude
  announced it as "Clear, applying" at 2026-10-13T00:56:01Z. The reviewer never explicitly confirmed it.
- **Q1-Q4 are Claude's encodings of the reviewer's chat answer of 2026-10-13T11:06:52Z** (rows `chat-07`..`chat-10`).
  Claude adjusted them after frame checks, proposed the adjustments at 11:13:28Z, and the reviewer approved them at
  11:24:38Z (`chat-11`). No review tool saved them: the follow-up launcher's `queue_followup_notes.csv` was never
  written.
- **O2/O3 and P1-P4 are Claude's encodings** of the origins-round answers the reviewer saved in the napari tool.
  O1 is part of P1, and O4 is part of P2.
- **The 5 `answer_overrides.csv` rows are Claude's encodings of reviewer comments.** Rows 125 and 261 were saved as a
  child of the orphan itself. Rows 214 and 241 had a comment and no saved answer. For row 342, Claude moved the parent
  from 302 to 341, its daughter.
- **The reviewer's chat message about orphan 600** (2026-10-12T18:44:16Z) was then saved in the tool as `M5-answer-01`
  (fragment of 547 556). Through the carry-over it became B2 688, and step 3 applies it.

### Columns

| column | meaning |
|---|---|
| `annotation_id` | stable id, e.g. `H4-edit-07`, `B2-answer-40`, `open-point-edit-17`, `graft-3`, `chat-08` |
| `kind` | edit, graft, answer, override, open_point_edit, note, seg_flag, scope |
| `step` | the chain step that applies the row (1, 2, 3, 6). Empty if no step reads it. |
| `id_space` | whose ids `track`/`parent` use: H4, M5, B2 (run track ids), B2 final (ids after step 4: hand tracks are 100000 + id), G_seg_a mask labels |
| `question_id` | the question answered: Q1-Q4, D26, O1-O4, P1-P5, `decisions Q1`-`Q7`, `open point <mother>` |
| `track` | the orphan (answers, notes, edits, overrides) or the track an edit acts on |
| `frame` | the frame the decision refers to (`t` in the original files) |
| `decision` | the decision verb: child / cont / fragment / move (edits, answers); assign / set_parent / merge_track / split_track / move_children (open-point edits) |
| `parent` | the parent(s) named by an edit, answer or override (space-separated for a fragment of several pieces) |
| `t_end` | last frame of a `move` edit |
| `confidence`, `rank_chosen` | as saved: Claude's confidence for the H4 edits, the tool's fields for answers |
| `flag`, `group` | segmentation flag and its merge group |
| `to`, `t0`, `t1`, `absorbed_into`, `why` | open-point edit arguments (see `apply_open_point_fixes.py`). `why` is the text logged to `summary.txt`. |
| `graft_node`, `mask_label`, `graft_parent` | progenitor graft: node P/X/Y (new tracks) or 1-4 (the T7 founder), its G_seg_a mask label at `frame`, its mother node |
| `comment` | verbatim text: the note/reason field of the original file, or the chat message. Whose text it is, is in `annotator`. |
| `question_text` | the question as the reviewer saw it on the sheet |
| `annotator` | who made the decision: `reviewer (...)`, `Claude (curation judgment, not reviewer-verified)`, `Claude (encoding of reviewer answer <id>)`, ... |
| `recorded_via` | how and when it was recorded (review tool and file, chat message with its UTC time, or the script that held it) |
| `saved_at` | the tool's save time: local time (PDT, UTC-7) for the napari tool; UTC (`Z`) for chat messages |
| `applied` | yes / no-pending / no-superseded (a later answer replaced it) / no-skipped (the step skipped it; see `applied_note`) / no-context (a comment or flag no step reads) |
| `applied_note` | how it was applied, or why not (often the step's own log line) |
| `related` | annotation ids it encodes, supersedes or was carried to |
| `input_file`, `input_row` | where step 0 writes it (relative to `sweeps/seg/`) and its row there. Empty for rows no step reads. |
| `original_file`, `original_row` | where the decision was first recorded: a project file and row, a script and line, or the session transcript and message uuid |

### Adding an annotation (e.g. P5) and re-running

1. Add the decision to `liberali_curation_annotations.csv` with a new `annotation_id`. Give it an honest
   `annotator`, `recorded_via` and `saved_at`, and the `related` id of the answer it encodes. For P5:
   - Change the reviewer's row `B2-origins2-answer-5` from `applied=no-pending` to `yes` (or add the clarified
     answer as a new row).
   - Add the encoding edits as new `open_point_edit` rows: `input_file=B2_bfs_mitotic_group/lineage_edits/open_point_edits.csv`,
     `input_row` 42, 43, ... in the order they apply, `question_id=P5`, and the `decision`/`track`/`to`/`t0`/`t1`/
     `absorbed_into`/`why` arguments. A new kind of input needs an entry in `explode_annotations.py`'s `SCHEMA`.
2. Update `SOURCE_SHA256.txt`. The `lf` line of every file step 0 writes must match, so run
   `python explode_annotations.py --out /tmp/x`, check the diff of the changed file, and record its new `lf` hash.
3. Run `run_curation.py --root <fresh folder> ...`. Every output downstream of the change will differ from
   `expected_sha256.txt`. Check the new `summary.txt` files, re-run the B7 override verification on a new override
   run, then record the new hashes in `expected_sha256.txt`. Track the new override run on the pinned BFS (see
   [Inputs](#inputs)); on a newer BFS the override is refused.

## The steps

Run from the work root with `CURATION_ROOT=<root>`. Paths are relative to the root.

**0. Explode the annotations.**
`python explode_annotations.py --out annotations --check SOURCE_SHA256.txt`
- Writes the 14 per-step decision files under `annotations/<input_file>` and verifies each one against
  `SOURCE_SHA256.txt`.
- The driver then copies them to where the steps read them:
  - `H4_minv100/lineage_edits/edits.csv` and `progenitor_graft.csv`;
  - `B2_bfs_mitotic_group/lineage_edits/open_point_edits.csv`;
  - `B2_bfs_mitotic_group/lineage_edits/review/queue_answers.csv` and `answer_overrides.csv`.
- For step 3, it keeps only the B2 answers saved by 2026-10-12T16:14:28, which is when step 3 originally ran. The
  5 later rows answer the open-points sheet and are applied in step 6. With them, the table is the same and the log
  gains three "SKIPPED" lines.

**1. Apply the 23 hand edits to H4.**
`python apply_lineage_edits.py sweeps/seg/H4_minv100/tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0
sweeps/seg/H4_minv100/lineage_edits/edits.csv sweeps/seg/H4_minv100/lineage_edits/corrected_t400`
- Reads H4's `object_id_to_track_id.csv` and the `edit` rows.
- Writes `corrected_t400/object_id_to_track_id.csv` and `edits_applied.txt`.
- Decision: Claude's 23 links: missed divisions, resumed nuclei and one move, up to T355.

**2. Hand tree with the T1-T6 progenitor graft.**
`python build_viewer_project.py`
- Reads step 1's table, H4's `tracking_data.json` and `tracking_statistics.csv`, the `graft` rows
  (`lineage_edits/progenitor_graft.csv`) and the G_seg_a masks for T1-T6.
- Writes `corrected_t400/viewer_project/`. This is the hand tree that step 4 carries onto B2.
- Decision: Claude's T1-T6 assignment:
  - P = T1/T2 label 1.
  - X and Y = T3 labels 1 and 2.
  - The T6 pairs are {2, 4} and {1, 3}.
  - T6 label -> founder is 2->1, 1->2, 3->3, 4->4.

**3. The queue answers and the H4 edits on B2.**
`python apply_queue_answers.py sweeps/seg/B2_bfs_mitotic_group`
- Reads:
  - B2's tracked masks, `object_id_to_track_id.csv` and `tracking_data.json`;
  - H4's tracked masks and the 23 edits, mapped onto B2 by mask overlap;
  - the B2 `answer` rows and the `override` rows.
- Writes `B2_bfs_mitotic_group/lineage_edits/corrected/`.
- Decision: the reviewer's queue answers (child / cont / fragment of a named parent), and Claude's 5 overrides of
  answers saved wrongly. Each row's `applied_note` quotes the step's log line for it.

**4. The figure's lineage on B2.**
`python build_final_lineage.py sweeps/seg/B2_bfs_mitotic_group 600`
- Reads step 3's table, B2's and H4's tracked masks, and step 2's hand tree.
- Writes `B2_bfs_mitotic_group/lineage_edits/final/`: `object_id_to_track_id.csv`, `lineage.csv` and
  `summary.txt`.
- Up to T400, a B2 detection takes the hand-tree track of the H4 nucleus it mutually half-overlaps. After T400 the
  run continues with the queue answers. Hand tracks are numbered 100000 + id.
- No new decision.

**5. The B2 viewer project** (a side output, not read later).
`python build_final_viewer_project.py sweeps/seg/B2_bfs_mitotic_group 600` writes `final/viewer_project/`.

**6. The open points, the origins and P1-P4.**
`python apply_open_point_fixes.py sweeps/seg/B2_bfs_mitotic_group sweeps/seg/B2_op`
- Reads B2's `final/` and the 41 `open_point_edit` rows (`lineage_edits/open_point_edits.csv`), in order.
- Writes `B2_op/lineage_edits/final/`, and links `B2_op/{tracked,configs,paths_csv}` to B2.
- Decision: Claude's encodings of the reviewer's answers:
  - Q1-Q4 (chat answer plus approved adjustments) and D26: the five mothers with more than two daughters.
  - O2/O3: the first origins round.
  - P1-P4: the second origins round.
- The evidence for each edit is in the script's docstring.
- P5 is recorded but not applied (`applied=no-pending`).
- The script asserts that no edit puts two whole nuclei in one frame of a track, and that no edit makes a mother
  outlive a new daughter.

**7. Carry the lineage onto B4.**
`python transplant_lineage.py sweeps/seg/B2_op sweeps/seg/B4_op 600`
- `B4_op/{tracked,segmented,configs,paths_csv}` are links to B4_bfs_T1_600. The driver makes them.
- Writes `B4_op/lineage_edits/final/`, including `lineage_override.csv`.
- A B4 detection takes the B2_op track it mutually half-overlaps. For T1-T6 it takes the hand tree's identity by
  mask label.
- No new decision.

**8. Undo fragment folds that are not fragments.**
`python fix_fragment_folds.py sweeps/seg/B4_op`
- Rewrites `final/` in place. The first time, it copies the replaced files to `final_before_fragment_fix/`.
- Rules (no human decision):
  - A folded piece stays folded only if it shares a voxel face with its nucleus. 1008 rows return to their own
    track.
  - A mother that kept her id at most 2 frames past her daughter's birth hands those frames to the late daughter.
  - A mother that lives on past a "daughter" is unlinked from her.

**9. The B4_op viewer project** (the figure pipeline reads its `features/features.parquet`).
`python build_final_viewer_project.py sweeps/seg/B4_op 600`

**10. The lineage tree figure.**
`python plot_lineage_tree.py sweeps/seg/B4_op 600`
- Writes `analysis/figures/lineage_T1-600.*`. The driver renames them `lineage_T1-600_resolved.*`, which is the
  project's name for this figure.
- The project's own `lineage_T1-600.*` is the tree of the superseded truth in `B4_bfs_T1_600/lineage_edits/final`.

**Check: the override run.**
`verify_override_run.py <B7 run> sweeps/seg/B4_bfs_T1_600 sweeps/seg/B4_op/lineage_edits/final/lineage_override.csv`
reports 0 differences in the LUT, the parents, 600/600 masks and the GEFF division edges. That holds for the
recorded B7 run. A B7 tracked on a BFS from #848 on holds its own tracking, not the override (see
[Inputs](#inputs)), and was not put through this check.

**Checks: what the reviewer saw** (`--checks`).
- The driver rebuilds the M5 queue and the B2 queue with `build_review_queue.py`, and re-runs the M5 -> B2 answer
  carry-over with `transfer_answers.py`.
- 13 of the 15 carried answers are identical to the B2 rows (apart from the carry-over timestamp). The reviewer
  re-answered the other two on B2.

## Verified

On 2026-10-13, three fresh work folders reproduced all 44 outputs in `expected_sha256.txt` byte for byte:
- the original scripts, unchanged;
- this folder's scripts reading per-step copies of the decision files;
- this folder's scripts reading only `liberali_curation_annotations.csv`, through step 0 (WORK3).

This covers H4 `corrected_t400` with its viewer project, B2 `corrected/` and `final/`, `B2_op/final`, and
`B4_op/final` with its viewer project. It also covers the figure PNG and counts, and the M5 and B2 review queues.
The PDF and SVG differ only in their embedded creation date and in matplotlib's random SVG ids, so they are not
hashed.

## Differences from the original project, and why

- **`B4_op/lineage_edits/final_before_fragment_fix/`**: the project's copy is the 07:16 state, before P1-P4.
  - Step 8 backs up only once, so its 09:12 re-run kept that copy. A fresh run backs up the 09:12 transplant
    instead, and `expected_sha256.txt` records that.
  - Running steps 6-7 without the P1-P4 rows reproduces the project's copy exactly.
- **`H4_minv100/lineage_edits/corrected/`** (2026-10-11 16:15) is not rebuilt.
  - It was an earlier pass with only the first 12 edits, made by an earlier version of `apply_lineage_edits.py`:
    track 53's parent is 856 there and 855 now.
  - No step reads it.
- **Superseded branch, not rebuilt**: `B4_bfs_T1_600/lineage_edits/` (2026-10-12 16:17). This was the earlier truth,
  verified by the B5 and B6 override runs. The project's `analysis/figures/lineage_T1-600.*` is its tree.
- **Script changes, none of which changes an output**:
  - The work root comes from `$CURATION_ROOT`, falling back to the folder above the script.
  - `plot_lineage_tree.py` writes `<root>/analysis/figures` and creates it.
  - `apply_open_point_fixes.py` reads its 41 edits from `lineage_edits/open_point_edits.csv`.
  - `build_viewer_project.py` reads the T1-T6 graft from `lineage_edits/progenitor_graft.csv`.
  - Both files are written from the annotations CSV in step 0, and the outputs are byte-identical.
  - `apply_lineage_edits.py` is a copy of the session script rescued to `analysis/recovered_scratchpad_20261013/`.
