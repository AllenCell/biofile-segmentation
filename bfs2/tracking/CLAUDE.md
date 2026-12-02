# Tracking lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## Corrective passes: plan every gate from pass 1, then apply them ALL in ONE re-track (CRITICAL)
`api._apply_corrective_passes` runs exactly **two** passes. Pass 1 tracks the raw masks. Every enabled
gate (`track_fragment_correction`, `track_bead_filter`, `track_fragment_rejoin`, `track_merge_split`)
is then planned from *that same* `tracking_data.json`, the targets are accumulated into one dict, and a
single re-track applies all of them at the mask-load hook in a fixed order (beads, rejoin, split).
- **Never re-track once per gate.** The original design nested `run_tracking` per gate, and a pass that
  forwarded only its OWN targets re-read the raw masks and erased the previous gate's work — beads came
  back while the log still reported both stages as having run. The nesting was deleted in the
  merge-split branch; do not reintroduce it.
- **Chaining is not merely slower, it changes the answer.** Each re-track OVERWRITES
  `tracking_data.json`, so a later gate plans against *corrected* tracks. `plan_fragment_rejoins` gates
  a shard on `volume >= 0.5 * frame_median[tp]`, and that median MOVES when another gate adds or
  removes objects. Measured on the AICS61 lattice series at T254: the bead filter dropped 6 objects
  from that frame, the median rose 829 -> 844 um3, the gate rose 414 -> 422, and a 420 um3 survivor
  that qualified without the bead filter silently stopped qualifying with it. Planning everything from
  pass 1 holds that median fixed by construction. Four passes also cost 95 min against 11 min of
  tracking; two passes are 38-47 min.
- **A single-flag test cannot catch the chaining bug**, which is why it stayed latent for as long as
  those gates existed. The guard is a test that enables two gates and asserts BOTH target kinds reach
  the applier.
- **Plans are keyed on `(timepoint, label_id)`, never track id.** Track ids are reassigned on every
  pass, so a plan keyed on them silently matches nothing. This also means a planned label can be gone
  by the time it is applied — an earlier gate may have removed or renumbered it — so every refusal
  path must log its reason. Silent skips hid ten unapplied merge splits across whole sessions.

## A detector checked only on the cases a reviewer NAMED has not been checked
Sampling bias reads as perfect accuracy. A bead-in-nucleus carve looked like **5/5 clean
separation** on the AICS61 series and was reverted the same day: those five labels were the three
the reviewer had flagged plus two "controls" that were the *merged objects* (T155/137, T212/191)
rather than the labels that actually carry bright cores (T155/70, T212/145). Scored over 18 whole
frames the same rule fired on **123 labels, ~7 per frame**, and nothing separated the three
confirmed ones: core volume (confirmed 38.6/47.8/109.0 µm³ against unflagged up to 126.9), peak
intensity (55.8–60.2k against 55.8–63.6k) and persistence all overlap.
- **Score the rule over whole frames the reviewer never mentioned** before claiming it separates.
  Counting only the cases you were handed measures the handing, not the rule.
- **A cue that identifies one population can invert for a neighbouring one.** Persistence finds a
  free fiducial bead, but `BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM`'s own comment already said a
  phagocytosed bead *moves with the cell* — so a FUSED bead is precisely the one that does not sit
  still (confirmed 4/9 and 1/9 frames against unflagged 9/9 and 8/9). Read the constants' rationale
  before assuming their cue transfers.
- Beads may only be filtered at close to 100% accuracy: deleting a mitotic nucleus teaches the
  segmentation model to erase them, which is far worse than leaving a bead in.

## A corrective pass that judges its own output is the last resort, not the first
Look for the evidence in pass 1 before adding a pass that re-reads pass 2. A third tracking pass
was added to revert merge-splits whose piece the tracker could not follow; reviewer verdicts on 37
annotated cases showed it reverted **4 genuine two-nucleus merges out of 7**, and piece lifetime
separated nothing at any threshold (approved reverts 0/1/2 frames, rejected 0/4/4). Every false
split was already visible in pass 1 as a chronically large nucleus that had dipped for a frame or
two — 0.87–1.24x its own lifetime median against 1.57–2.68x for every confirmed split — so one
guard in the planner replaced a whole 20-minute pass and got a better answer.
- **A rolling baseline cannot flag its own anomaly.** The 3-frame window the trigger compares
  against is the thing that dipped, so a rebound reads as a jump; the track's own lifetime median
  is the reference that does not move with the defect.
- Deleting the extra pass is a better outcome than optimising it. The planned follow-up here was an
  in-place undo to make pass 3 cheap — wasted work, because the pass should not have existed.

## The sliding-window tracker never sets `avg_diameter` — "fixing" that regressed Figure 5 (CRITICAL)
On the default path (`track_global_window > 0`) `NucleusTracker` never sets `avg_diameter`, so
`detect_mitosis_by_volume` never runs and every diameter gate falls back to the search radius. It
reads like a bug: the detector has been dead on that path since it was added, and the four settings
only it reads (`track_mitosis_volume_percentile`, `track_daughter_max_distance_factor`,
`track_daughter_volume_ratio_max`, `track_min_track_length_for_mitosis`) do nothing there.
Setting `avg_diameter` on the window path was built, unit-tested green, and then re-run on the
Figure 5 lattice series (T100–T299, scored with the figure's own reference): **106/106 confirmed
divisions with 1 false call became 83/106 with 4**. The volume detector reads a mother's prophase
condensation (0.4–0.7x her usual volume) as a division one to five frames early and takes an
established neighbour 10–15 µm away as the second daughter, giving double divisions, orphaned real
daughters and identity swaps. The window path keeps the search-radius gates on purpose, warns when
one of those four settings is changed, and
`test_track_timepoint_sliding_window_keeps_avg_diameter_unset_and_skips_volume_mitosis` pins it.
- **A tracking change is validated on a scored real series, not on synthetic tests.** The synthetic
  division was found correctly before and after; only the 200-frame series showed the damage.
- **"The code never runs" is not "the code is safe to turn on".** Measure what dead code does on
  real data before reviving it; deleting or documenting it may be the better fix.

## Relabeling a big label volume: four ways to make it 3x slower than it has to be
A continuation merge doubled a 2-pass lattice run, 40 min to 83. None of it was in the new
tracking passes: it was `_relabel_tracked_masks`, 18.9 min per pass against 4 s when the
merge is off. Measured per file on a real 702x970x1014 uint16 mask (1.4 GB in memory,
3.2 MB on disk), whole-path cost went **6.79 s -> 2.11 s** and output **13.0 MB -> 4.6 MB**.
Verified end to end on the same 200-timepoint series: **83.2 min -> 56.8 min**, relabel
**18.9 -> ~7.3 min per pass**, mask series back to **0.83 GB, all zstd** (it had been 1.75 GB
with 111 LZW files beside 89 zstd). Outputs are byte-identical across the two runs -- same
379 tracks, 95 divisions, 38204 detections, same track id set, no track's frame list or
volume changed -- which is the only thing that makes a perf change safe to keep.
- **An `int64` LUT indexing a `uint16` volume allocates 4x the input and costs 4x the time.**
  `np.arange(m + 1, dtype=np.int64)` then `lut[mask]` turns 1.4 GB into a **5.5 GB int64
  result** — **2.71 s vs 0.71 s** native — and it is immediately cast back down. Build the
  LUT in the narrowest dtype that holds every value it may *emit* (`_tracked_mask_dtype` of
  the max over `m`, the remap's values, and any `orphan_floor + m`), then `astype(...,
  copy=False)` so the cast is free when it already matches. Bound the output with
  `lut.max()` (O(labels)), never `relabeled.max()` (another 690 M-voxel pass).
- **Don't call `np.unique` on the volume to answer a question `max()` already answers.**
  It cost **2.01 s per frame** purely to drive "does this frame contain a remapped id".
  `m = int(mask.max())` once, then `any(0 < old <= m for old in remap)`
  (`orchestrator.py`), is a conservative pre-filter for that and reuses a max() you already
  need. Hoist the max: written inline in the generator it rescans the whole volume once per
  remap key. The filter never says no for a frame that holds a remapped id, but it can say yes
  for one that does not (labels {2, 5} with a remap of 3), so such a frame is still read and
  scanned — that costs time, never correctness. Keep the full label scan only where the labels
  themselves are needed (here, the compaction path's orphan remap).
- **An "affected" set containing items that cannot hold the thing you are changing defeats
  the optimization silently.** `affected_tps` unioned the merged child's span with the
  ROOT's, but a relabel only rewrites the child's OLD id and a track's label appears only in
  its own frames. Roots are often movie-length, so 9 merges marked **200 of 200** timepoints
  where the children alone cover 106 — every extra file read and scanned to hit an
  early-exit. The early-exit hid it: the work looked free because nothing was written.
- **A rewrite path that hardcodes a codec the writer didn't use silently inflates the
  dataset.** The tracking loop writes with `mask_compression` (**zstd** by default); the
  relabel wrote `compression="lzw"`, tripling every file it touched. One run ended with
  **111 LZW files beside 89 zstd** and the series at **1.75 GB vs 0.83 GB**. Preserve the
  source file's own codec (`TiffFile(...).series[0].pages[0].compression`) rather than
  naming one, so the series stays consistent whatever the project set.
- **Build a per-file cost model and check it reproduces the observed wall time before
  changing anything.** read 0.83 s + unique 2.01 s + int64 LUT 2.71 s + write, times ~111
  rewritten frames, lands within a minute of the measured 18.9 — which is what proved the
  slowdown was this function and not the new passes, without profiling a whole run.
- **But do NOT quote a wall time from that model.** The same single-file benchmark that
  localized the cost correctly was **2x optimistic** as a predictor: 2.11 s standalone
  against **~4.1 s in situ**, because it re-read an already-cached mask and wrote to a local
  temp dir, while the run reads and writes the network-backed output directory under
  concurrent load. Predicted ~47 min, measured 56.8. Use the model to find WHERE the time
  goes; measure a real run to say HOW MUCH you saved. Same cold-vs-cached trap as the
  OME-Zarr reader benchmarks above.
- **A model built from the RUN'S OWN phase timings does predict, though — the distinction is
  which model, not whether to model.** The next optimization on the same function (compose
  the two continuation remaps, relabel once instead of twice) was estimated at ~9.5 min from
  log timestamps alone — `merge -> post-filter` 7.7 min and `merge -> saved` 4.7 min, read
  straight out of the run that had just finished — and measured **9.7** (71.2 -> 61.5 min).
  Within 2%, because the inputs were already in-situ: real files, real filesystem, real
  concurrency. A standalone benchmark of one file has none of that and was 2x out. So: time
  phases from the log of a real run to predict; use a micro-benchmark only to localize.
  **File**: `bfs2/tracking/orchestrator.py`, `bfs2/tracking/nucleus_tracker.py`.

## A parity test scoped to PART of a family passes while the rest of it drifts (CRITICAL)
`params_to_tracking_request` is what `bfs batch` builds its request from; the GUI track page instead
spreads `tracking_tuning_params_from_csv`. Two builders for one CSV, pinned by
`test_both_request_builders_agree_on_every_corrective_gate` — which compared **7 attributes**. The
mapper carried 30. The other 23 were never compared, and **12 of them were mapped by the GUI and by
the REST API but by neither the CLI nor the adapter**: the whole mitosis family
(`track_mitosis_cost_threshold`, `track_daughter_*`, `track_min_track_length_for_mitosis`, …), the
whole continuation family (`track_merge_continuations`, `track_continuation_*`) and
`track_min_volume_um3`. A registered, documented `track_merge_continuations=TRUE` therefore worked in
the GUI and did **nothing** under `bfs batch`, with nothing in the log to say so — the exact
headless/GUI parity break the shared mapper exists to prevent. Green CI, 11 passing tests in that
very file.
- **Pin the WHOLE family, derived from the mapper**, never a hand-listed subset: iterate
  `_TRACKING_TUNING_PARAMS` and assert every attribute agrees. A hand-written list silently stops
  covering each param added after it.
- **A parity fixture needs a non-default value for every key, and a test that says so.** Where both
  builders ignore the CSV they both return the dataclass default and agree — the assertion passes
  vacuously. `test_the_tuning_fixture_covers_every_param_with_a_non_default_value` fails if a fixture
  cell equals the default or a key is missing.
- **Build the fixture explicitly; do not compute "a different value" from the default.** The first
  probe did `{True: "TRUE", False: "TRUE"}.get(default)` to flip bools, and `hash(0.0) == hash(False)`,
  so the float `min_volume_um3` default of `0.0` matched the `False` key and got `"TRUE"` — unparseable
  on both sides, both fell back to `0.0`, and the gap read as 11 params instead of 12.
- **`_get_param` coerces to the DEFAULT's type, so an int default rejects `"3.0"`** — `int("3.0")`
  raises and the `except` silently returns the default. A spreadsheet writes integers as floats, so
  pass a float default and wrap: `int(float(_get_param(params, key, 2.0)))`. Mirrors the shared
  mapper's `int(float(...))`.
- Note `isinstance(default, bool)` must be tested **before** `isinstance(default, int)` in any such
  helper — `bool` subclasses `int`, so the int branch would swallow every flag.
