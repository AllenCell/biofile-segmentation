# Data Viewer v5 — lineage click-filter, dual-axis, axis labels, minimal default, layout polish

> Status: PLAN (2026-06-15), branch `feat/data-viewer-polish` (LOCAL commits only).
> Implemented via `.claude/wf-data-viewer-v5.js`. Builds on v4 (unified draggable grid,
> classifier selection, lineage dendrogram).

## Bugs

### F41 — Lineage: click a node → filter to ONLY that node's parent+daughter subtree; full tree when nothing selected
- Clicking a lineage node does NOT filter/zoom to just that node's parent+daughter
  subtree, and with no track selected it does not show the full, fit-to-view, zoomable
  tree. Root cause is the app wiring in `_update_lineage`: when no explicit track filter
  is set it seeds `focus_tracks` to the capped plotted track set (≈ the whole tree), so
  it never shows a clean full-tree default and never tightly frames a clicked subtree.
- Fix: (a) NO track filter → `focus_tracks=None` so `build_lineage_tree_figure` fits the
  FULL tree (zoomable). (b) Clicking a node sets the selection to that node's
  parent+daughter group (already via `_lineage_select`) so the lineage (and other panels)
  filter to that subtree, and the lineage zooms to it. (c) Clearing the selection returns
  to the full tree. Verify the click path actually narrows to the subtree, not the whole
  tree. Files: `app.py` (lineage callback), `lineage.py` if a helper gap exists.

### F42 — Two Y features should plot as a DUAL Y-AXIS chart
- Selecting two Y features doesn't produce a dual-axis plot. `ChartSpec.dual_axis` exists
  and the builder handles it, but the app never sets it. Fix: when exactly two Y features
  are selected, auto-enable dual axis (or a "Dual axis" toggle defaulting ON for 2 Y);
  pass `dual_axis=True` into `build_chart_spec`. Files: `track_plots.py` (confirm
  builder), `app.py` (set dual_axis for 2 Y).

### F43 — Y-axis label must fit the plot window
- Long feature names (e.g. `gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop`)
  overflow/clip the Y axis. Shorten the axis TITLE (e.g. a readable short label / ellipsis
  with the full name on hover, or smaller font + automargin) so it fits. Files:
  `track_plots.py` (axis-title shortening helper + automargin).

### F44 — X-axis label is often not displayed
- The X axis title is frequently missing/cut off (margin/automargin). Ensure the X title
  always renders (bottom margin / `automargin=True`). Files: `track_plots.py`.

## Layout / defaults

### F45 — Open with a MINIMAL default (not a large set of plots)
- The viewer still opens with a large default panel set. Open minimal: a single panel
  (or none) plus the top "Add panel" toolbar; the user builds the view. (Saved default,
  if any, still applies — but the BUILT-IN default must be minimal, not 4+ panels.)
  Files: `app.py` (built-in default config).

### F46 — Filtered-objects table is an ADDABLE panel, not always-on at the bottom
- The data table should appear only when added via the top "Add panel" menu (a "Table"
  panel type), not as a permanent bottom card. Files: `app.py` (table as a panel type;
  remove the always-on bottom card).

### F47 — Regression fit controls at the TOP, under the objects/tracks/timepoint stats
- Move the "Fit linear/exponential" controls to the top, directly under the KPI stats
  row (objects / tracks / timepoints / mean·median). Files: `app.py`.

### F48 — QC mode defaults to "Show only" on open
- The QC Exclude/Show-only toggle should default to "Show only". Files: `app.py`.

### F49 — X-units: Frames / Minutes / Hours (post-v5, shares track_plots+app)
- The X-units toggle (today Frames/Minutes, F32) must offer THREE options: Frames,
  Minutes, Hours. Hours = `timepoint * interval_min / 60`; axis label "Time (h)".
  Generalize the minutes-only scaling: add `ChartSpec.x_time_unit` ("frames"/"minutes"/
  "hours") alongside `x_time_interval_min`; `_x_series` scales by the unit and
  `_x_axis_title` labels "Time (min)" / "Time (h)". Regression slope units become
  `<y>/min` or `<y>/h` to match. Files: `track_plots.py` (unit-aware scaling + label),
  `app.py` (3-option SegmentedControl; pass unit + interval; fit-unit string),
  `regression.py`/wiring (h vs min). Implemented after v5 lands (same files).

### F50 — Lineage tooltips include node volume (post-v5)
- Lineage node hover should show the track's nuclear volume (µm³) for displayed nodes
  (e.g. mean over the track, or volume near division). Pass a per-track volume map into
  `build_lineage_tree_figure` and add it to the node customdata + hovertemplate.

### F51 — Lineage: volume-conservation ratio at division (post-v5)
- At a division node, compute volume conservation = (vol(daughter1) + vol(daughter2)) /
  vol(parent) measured around the division (parent's volume just BEFORE division, each
  daughter's volume just AFTER), and show it in the parent/division node tooltip (≈1.0 =
  conserved). Files: `track_data.py` (per-track + at-division volume helper;
  `division_volume_conservation(scene, graph) -> {parent: ratio}`), `lineage.py` (tooltip),
  `app.py` (wire from store + graph).

### F52 — Trellis must resize to fit the window when filtered to few tracks (post-v5)
- F13 fixed panel size so MANY tracks don't compress; but filtering to 1–2 tracks now
  leaves the trellis at the fixed multi-column dimensions (tiny panels in a wide grid).
  Make the trellis column count ADAPT: `cols = min(trellis_cols, n_facets)` so 1 facet
  fills the width, 2 facets use 2 columns, etc., and the panels expand to fit the display
  window. Files: `track_plots.py` (`_build_trellis` adaptive columns).

### F53 — Trellis X axis must honor the selected time units (post-v5)
- The trellis X stays in frames even when Minutes/Hours is selected. `_build_trellis`
  must apply the same `_x_series` scaling + `_x_axis_title` (F49 x_time_unit) as the
  line/scatter builders, and the app must pass the unit/interval into the trellis path.

### F54 — Lineage Y axis uses the selected time units (post-v5)
- The lineage dendrogram Y axis is "Timepoint"; when Minutes/Hours is selected it should
  read time (timepoint × interval, ÷60 for hours) with label "Time (min)"/"Time (h)".
  Add a time-unit + interval to `build_lineage_tree_figure` so the Y spans/labels scale;
  the app passes the active unit/interval.

### F55 — Lineage nodes show the track id as a persistent label (no hover needed)
- Lineage node markers should render the track id as visible TEXT (mode "markers+text",
  text=track id), so ids are readable without mousing over. Files: `lineage.py`.

### F56 — Trellis: left-click-drag PANS (translate up/down/left/right)
- Left-drag on the trellis should pan/translate the view (not box-zoom), complementing
  scroll-to-zoom. Set the trellis figure `dragmode="pan"` (keep box/lasso available via
  the modebar). Files: `track_plots.py` (`_build_trellis`).

## Workflow (`.claude/wf-data-viewer-v5.js`)
- **Phase 1 — Backend (track_plots)**: F42 dual-axis (confirm/auto), F43 Y-label fit
  (shorten + automargin), F44 X-label always shown. Unit tests.
- **Phase 2 — App (single app.py owner)**: F41 lineage click-filter + full-tree default,
  F45 minimal default layout, F46 table-as-panel, F47 regression-to-top, F48 QC default,
  F42 dual-axis wiring. Pure-helper unit tests.
- **Phase 3 — Validate + review**: unit tests + ruff + mypy + lazy-import smoke + a real
  `build_dash_app` BUILD SMOKE (construction errors are invisible to pure-helper tests).
  Review for the lineage click behavior, dual-axis, label rendering, and minimal default.

## Guardrails
- Heavy/optional imports inside `build_dash_app`/callbacks; `app.py` top level only from
  `bfs2.analytics`. `customdata[0]` stays `track_id`. SQL parametrized. Local commits only.
