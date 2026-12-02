# Retaining observed nuclei through terminal segmentation merges

## Retention and export consistency

Short tracks can be real nuclei that become inseparable in the next segmentation.
Before length-based mitosis cleanup and quality filtering, inspect consecutive
segmentation volumes for a disappearing object and a continuing host. Preserve the
observed track when both retain more than half their voxels in the same next-frame
object, their prior volumes are within a factor of four, and the fused volume is
65–135% of their sum. Verify source-mask areas against the current tracker records;
modified objects whose areas differ are not evaluated against obsolete masks.

These are conservative, **experimental review criteria**, not independently
validated biological classification thresholds. A retained record carries
`terminal_merge.status = segmentation_merge_candidate`, voxel overlap and volume
ratios, and timepoint/object identifiers. These identifiers survive track-ID
compaction. Retention exempts length-based deletion only; other quality gates and
multiway-lineage adjudication remain in force. Retention alone does not infer a
parent edge. The separate image-supported repair below can correct an existing
two-daughter assignment. Neither operation assigns hidden voxels to a daughter,
infers apoptosis, or resolves the fused object.
Existing temporary-merge rejoining still runs before this terminal-merge check.

After all lineage edits, compaction and any curated override, reconcile every
exported frame's nonzero mask labels with its final track records. Remove excluded
IDs from masks and record them in `tracking_mask_consistency.json`. Missing expected
labels, failed mask writes and failed relabels abort final export. A partially read
input series retains the existing incomplete-run status and explicitly records
failed timepoints; it is never reported as a complete verified series.

## Original two-frame evidence (21 October)

Source project: `D:\BFS_tracking_figure\exp\rerun_2.37.2_dualgpu`.
The original `tracking_data.json` SHA-256 is
`1f05b908f7432c59fa6ef5ba82cc48046b03d20763c87c7be1047efa1f21ddab`.
The source masks and metadata were not modified.

Label 349 is present at **T210**, not T211. It contains 132,552 voxels, exactly
segmentation object 208. At T211, 87,904 of those voxels overlap tracked label 353
(segmentation object 181). The same T211 object also retains 158,096 voxels from
T210 label 353 (segmentation object 182).

| Observation | Fraction |
| --- | ---: |
| T210 label 349 retained in T211 label 353 | 0.663166 |
| T210 label 353 retained in its T211 object | 0.715185 |
| T211 fused volume / sum of both T210 volumes | 0.766227 |

The old minimum-length filter drops the reconstructed observed 349 record. The
proposed filter retains it with a terminal-merge flag. The prior record was already
absent from the archived JSON, so this is a **post-filter replay from measured
masks**, not an end-to-end rerun or evidence that the current linker independently
recovers the correct parent/daughters.

To avoid checking only the named case, all 207 track IDs represented in the two
complete volumes were examined. This included reconstructing every observation
missing from JSON: 349, 351 and 307. **351 also qualifies**, with overlap fractions
0.707443 and 0.879042 and combined-volume ratio 0.956668. Its biological correctness
has not been adjudicated. 307 does not qualify in this two-frame window. The exact
measurements are in [the audit JSON](terminal-merge-T210-T211.json).

## Review outputs

`D:\BFS_tracking_figure\exp\label349_merge_fix_review_20261021` contains:

- `postfilter_replay.json`: baseline/fixed minimum-length behavior for 349.
- `all_label_control_audit.json`: full-frame audit including missing JSON labels.
- `review_T210_T211/`: copies of the two full-volume tracked masks with matching
  JSON, pickle and object-to-track CSV. Observed 349 and 351 are retained as
  candidates. No new T211 partition or parent assignment is invented.
- `review_export_receipt.json`: independent voxel readback and original-file hashes.
- `replay349_merge.py`, `audit_all_labels.py`, `export_review.py`: local replay
  harnesses. Run from this BFS worktree with `python - < path/to/harness.py`; each
  asserts the imported checkout. They require the original local dataset.

These two-frame review outputs are **not replacement Figure 5 benchmark outputs**.
Reviewing 351 and replaying the complete tracking sequence, including segmentation
correction if needed, are necessary before accepting new lineage accuracy scores.
Full-series runtime overhead and false-positive retention have not been measured.
The complete-volume T210–T211 evidence scan took about 17 seconds locally.

## Initial retention validation (21 October)

- Tracking suite: **1,404 passed**, 29 slow/GPU tests deselected.
- Focused tests in a second environment (Python 3.13.15, NumPy 2.5.2): **49 passed**.
- All 12 new/changed regression checks fail on the unmodified `a6051a09e` tree;
  the end-to-end ghost-label test fails with mask IDs `{1, 2}` versus JSON `{1}`.
- Synthetic negative controls cover disappearance, a tiny fragment, an inflated
  host and stale source-mask areas. Other tests cover daughter cleanup, missing
  labels, failed writes/relabels and serialization of merge evidence.
- Changed files pass Ruff. Repository-wide Ruff has the same 50 pre-existing
  findings as the baseline. Scoped mypy has the same 22 existing findings in the
  orchestrator/tracker as the baseline; the new module adds no type errors.

## Fragment-rejoining and parent-link repair (22 October)

The first full rerun exposed a separate failure: corrective fragment rejoining
absorbed all 132,552 voxels of T210/object 208 into unrelated object 187. Keeping
short terminal-merge tracks alone could not repair a mask already united earlier.

The planner now respects measured merge partners for both participants. It rejects
a proposed union with an unrelated third object. Observations with a repaired
division assignment are protected at that frame. A genuine same-partner fragment
rejoin remains eligible when no repaired division contradicts it.

A separate conservative parent repair considers only an orphan born with an
existing linked sister and merging into the other assigned daughter. It requires
positive measured fluorescence: the assigned pair must violate the existing
integrated-signal sister ratio limit (2.09), the replacement must satisfy it, and
the normal division geometry, volume and signal gates must accept the proposal.
Missing image evidence and competing proposals abstain. The algorithm reads no
annotations and contains no special track IDs or timepoints.

For this case, the measured true-daughter signal ratio is 1.021 versus 2.219 for
the incorrectly assigned neighbor/sister pair. The local replay repaired the
parent links, but the first rerun attempt exposed another union involving the
displaced neighbor. That incomplete attempt was stopped and preserved; symmetric
protection of both merge participants was added before repeating the full run.

The completed replacement run uses commit
`8ec5ffe7531d538c0e854ba8fa830ca4bab93acb` in
`D:\BFS_tracking_figure\exp\rerun_rejoin_lineage_fix_20261022_v2`. It completed
all 200 frames and both passes in 1,713.41 seconds (28 min 33 s). Its final JSON
retains the reviewed daughter as track 336 at T210/object 208. Parent 321 links
exactly to daughters 336 and 337, and both daughters point back to parent 321.
The neighboring T210/object 182 is track 338 and is not assigned that parent.
The corrective pass joins only `[206, 204]` at T210.

The T211 segmentation is still fused. Retaining the observed T210 daughter and
its true parent does not recover a separate hidden T211 mask or establish its
later trajectory. Terminal-merge flags remain review evidence.

Packed integer overlap keys replace the slow two-column row sort without changing
counts; wider-than-32-bit labels retain an exact fallback. The two merge scans took
approximately 1 min 56 s and 1 min 38 s, versus 21 min 46 s and 17 min 42 s in the
previous full run. Total runtime is a workstation comparison, not a controlled
performance benchmark.

Updated validation: 1,413 tracking tests passed (29 slow/GPU deselected); 60 focused
tests passed in both a second Python environment and native Windows. Full CPU CI
on the executed commit passed 15,787 Linux tests and 15,756 Windows tests:
[CI run](https://github.com/AllenCell/biofile-segmentation/actions/runs/39812220594).

Independent readback verifies all 200 final masks against JSON and all source
segmentation hashes unchanged. Daughter 336 owns exactly the 132,552 voxels of
source object 208, with no added neighbor voxels. All exported parent-to-child
links are reciprocal. Using the unchanged Figure 5 annotations and exclusions,
the run retains 354 IDs and 233 final cells; it scores 106 true-positive events,
zero false negatives and one false positive (precision 99.065%, recall 100%,
F1 99.531%). The already-reviewed T278 false positive remains. No reviewed window
regresses and no new division prediction lies outside the review windows.

The original Figure 5 run scored 105/106 positives with one false positive
(F1 99.057%). The prior retention-only run already scored 106/106 but failed the
exact daughter check. Event scores therefore do not substitute for this spatial
and lineage audit. Detailed results, frozen reference hashes and rerun scripts
are in the figure repository's
[`rejoin_fix_full_2026-10-22` comparison](https://github.com/derekthirstrup/bfs-paper-figures/tree/feat/merge-fix-tracking-comparison/data/lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22).
