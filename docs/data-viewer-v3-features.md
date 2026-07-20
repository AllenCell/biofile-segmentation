# Data Viewer v3 — Customizable layout, lineage rewrite, tracking features

> Status: PLAN (2026-06-15), branch `feat/data-viewer-polish` (LOCAL commits only —
> no push until the whole feature set works; one PR to conserve CodeRabbit reviews).
> Implemented via `.claude/wf-data-viewer-v3.js`.

## Bugs

### F21 — Lineage selection gates ALL plots (trellis shows nothing)
- The lineage tree is an always-on card; clicking a node sets `dv-tracks`, which
  filters every plot, with no way back. Fix: lineage becomes a selectable plot type
  (F19/F18). When no lineage panel is active, `dv-tracks` is not driven by lineage and
  ALL tracks show in the trellis/other plots. A lineage panel drives the other panels
  only when present and a selection is made; provide a clear/reset.

### F23 — 3D scatter view does not show up
- Selecting `scatter3d` renders nothing. Diagnose: chart-type control may overflow/hide
  the option, the centroid query may return no rows, or the 3D graph needs an explicit
  height. Fix so `scatter3d` is selectable and renders the rotatable/zoomable centroid
  cloud (it feeds `get_track_centroids_3d` → `build_scatter3d`).

## Features

### F22 — Tracking features are plottable (not just measurement features)
- Merge `tracking_statistics.csv` (under `tracked/<run>/<scene>/`) into the queryable
  table. It carries per-(track, timepoint) tracking features: `displacement`,
  `integrated_distance`, `distance_traveled`, `linearity`, `lifetime`, `final_age`,
  `trajectory_x/y/z`, `area`, `volume_ratio_to_median`, `parent_object_number`. Join on
  normalized scene + `object_id` + `timepoint` (LEFT JOIN, like predictions). These
  columns then appear in the X/Y/color/filter dropdowns alongside `gpu_*`/`cp_*`.
- Files: `track_data.py` (discover + join tracking stats; expose columns).

### F20 — Lineage viewer rewrite: real tree, interactive, scrollable
- Current figure looks nothing like the napari SVG export. Rebuild
  `build_lineage_tree_figure` as a proper **dendrogram**: time/generation on the Y
  axis, tracks as vertical segments, division edges parent→daughters (matching the
  napari "export tree as SVG" style). Make it an interactive HTML plot where nodes are
  **clickable AND lasso-selectable** (Plotly `selectedData` → track ids via
  `customdata[0]`). Trees are huge, so size the figure by node count (fixed per-node
  spacing) and put it in a **scroll** container (both axes) so it's usable.
- Files: `lineage.py` (layout + figure), `app.py` (lasso/click → selection; scroll).

### F18 — Draggable + resizable plot panels (customizable view)
- Replace the single fixed chart with a grid of plot **panels** the user can drag to
  rearrange AND resize to fit several into the view at once. Use a Dash draggable/
  resizable grid component (`dash-dynamic-grid-layout` preferred — drag handles, resize,
  add/remove, layout serialization; else `dash-draggable`). Each panel renders a chart
  bound to the shared filter state; panels can be removed.
- Files: `app.py` (grid layout + per-panel chart callbacks), dep in `analytics` extra.

### F19 — Plot-type palette (click/drag to add a panel)
- A palette of plot types (scatter, line, trellis, scatter3d, histogram, box, violin,
  bar, stacked_area, **lineage**). Click or drag a type to add a panel of that type to
  the view. Removing a panel returns the slot.
- Files: `app.py`.

### F24 — Save / reload / share the full view configuration
- Extend presets (F12) to capture the FULL dashboard config: panel layout (positions/
  sizes), the plot type of each panel, and all filter/control settings — saveable and
  reloadable so a configured view can be handed to a collaborator who loads it and sees
  the same plots+filters without re-setting anything. Persist as JSON under
  `<project_root>/.data_viewer/presets.json`; add Export/Import preset (download/upload)
  so configs can be shared as files.
- Files: `presets.py` (view-config schema + export/import), `app.py` (serialize/restore
  layout + panels + filters).

### F25 — Mouse scroll-wheel zoom on every plot
- Plotly 2D plots ignore the scroll wheel by default. Set the `dcc.Graph` `config`
  `scrollZoom: True` on every chart panel (and the lineage plot) so the wheel zooms
  in/out; 3D already supports it. Keep the modebar available.
- Files: `app.py` (Graph `config` for all panels).

## Workflow (`.claude/wf-data-viewer-v3.js`)
- **Phase 1 — Backend (parallel, disjoint files)**: `track_data.py` (F22 + F23 backend),
  `lineage.py`/`track_plots.py` (F20 tree + lasso + scroll sizing; F23 scatter3d),
  `presets.py` (F24 view-config schema + export/import). Unit tests each.
- **Phase 2a — App bugs+features (single app.py owner)**: F22 dropdowns, F23 3D fix,
  F21 lineage non-gating, F20 lasso/click + scroll wiring. (Independently committable.)
- **Phase 2b — App layout overhaul (single app.py owner, after 2a)**: F18 draggable+
  resizable grid, F19 palette, lineage as a panel type, F24 save/load/share full config.
- **Phase 3 — Validate + adversarial review**: unit tests + ruff + mypy + lazy-import
  smoke; review for crashers, the gating fix, 3D rendering, and contract drift.

## v3.1 — scatter3d trajectories + lineage cross-link (staged: `.claude/wf-data-viewer-v3.1.js`, after v3)

### F26 — scatter3d: connect centroids of the same track with lines
- The 3D scatter should draw a trajectory line per track (one continuous `Scatter3d`
  `lines+markers` trace per track, ordered by timepoint), not just disconnected points,
  so a track's path through space is visible. Only meaningful in per-timepoint mode
  (mean mode is one point per track).
- Files: `track_plots.py` (`build_scatter3d`).

### F27 — scatter3d tooltip shows `t=null`
- The 3D hover shows `t=null` because the per-track-mean centroid row carries no
  timepoint. Fix the 3D hovertemplate/customdata: in per-timepoint (Time) mode show the
  real timepoint; in Mean mode omit the timepoint line (show track id + x/y/z) rather
  than `t=null`.
- Files: `track_plots.py`.

### F28 — Click a scatter3d object → lineage tree zooms to that track's subtree
- Clicking a point in scatter3d focuses the lineage panel on that track: zoom the
  lineage figure to the clicked track's parent + daughter subtree (set the figure's
  axis ranges around that subtree) so the relevant part of the (huge) tree is shown.
- Files: `lineage.py` (`lineage_subtree_bounds(graph, track_id)` + a `focus_track` arg
  on `build_lineage_tree_figure` that sets the zoomed axis ranges), `app.py` (scatter3d
  `clickData` → drive the lineage panel's focus track).

### F29 — Filtered object table shows only 25 rows
- The ag-grid pages at 25 rows, often too few. Increase the default page size and add a
  "rows per page" control (e.g. 25/50/100/500/All); the fetch already returns the full
  filtered/selected set (table_row_limit), so this is a display/pagination change.
- Files: `app.py`.

### F30 — Save layout as DEFAULT, auto-loaded on launch (incl. a 4-panel default)
- A "Set as default" action saves the current view config (panels + layout + filters) as
  the default; on launch the dashboard auto-loads that default so it does not need to be
  rebuilt each session. Ship a sensible built-in default 4-panel layout: scatter3d +
  lineage tree + trellis + one of line/box/violin. Persist the default in the presets
  store (reserved name, e.g. `__default__`) under `<project_root>/.data_viewer/`.
- Files: `presets.py` (default get/set), `app.py` (apply default on initial render).

### F31 — Lasso/box select in ANY plot cross-filters ALL panels
- Selecting tracks via lasso/box in any visualization panel (scatter, line, trellis,
  scatter3d, lineage) sets the shared `dv-tracks`, so every panel updates to the new
  selected track(s). Each panel's `selectedData` → `selection_to_track_ids` → `dv-tracks`
  (allow_duplicate), and the new selection is pushed to napari.
- Files: `app.py` (a selection callback covering all panel graphs).

### F32 — Time-unit X axis (minutes) via a timelapse interval, fit slopes in physical units
- The X axis, when `timepoint`, should optionally plot in TIME units (minutes) =
  `timepoint × interval_min`, labelled "Time (min)". The timelapse interval (min/frame)
  currently exists only as a spheroid-fluidization widget (metrics are `/min` when set,
  `/frame` at the default 1); file metadata also carries `time_interval_ms`
  (`metadata_extractor.py`). Plan:
  - Add a "Timelapse interval (min/frame)" widget to the **Load Data** page
    (`load_data.py`) that persists to the analysis params, defaulting from extracted
    `time_interval_ms / 60000` when available (else 1.0).
  - The Data Viewer reads that interval (from the project params/config at launch, with
    an in-dashboard NumberInput to override) and adds an X-units toggle (Frames / Minutes)
    for timepoint X; minutes scales the axis and relabels it.
  - Regression (F10) reports the slope in physical units when X is minutes — e.g. a
    volume-vs-time linear fit reads **µm³/min**. `regression.py` takes optional x/y unit
    labels and includes them in the equation/coefficients; the app passes "min" + the Y
    column's unit (µm³ for the volume column).
- Files: `load_data.py` (widget + persist), `track_data.py`/config (read interval),
  `track_plots.py` (X scaling + label), `regression.py` (unit-aware results),
  `app.py` (interval control, X-units toggle, fit-unit reporting).

### F33 — Persist the lasso selection across fits (compare linear vs exponential)
- After fitting linear, the lasso-selected datapoints disappear, so the user can't
  re-fit the SAME points with exponential to compare. Persist the selected (x, y) points
  (store the selectedData / extracted arrays in a `dcc.Store`) so "Fit linear" and "Fit
  exponential" both operate on the same retained selection without re-lassoing, and keep
  the selection visible (don't clear it on fit; use uirevision / retained selectedpoints).
- Files: `app.py`.

### F34 — Show fit results inside the plot, not a stretched box below
- Render the fit metrics (R², coefficients, equation, units) as an in-plot ANNOTATION
  (corner text box on the figure) via `add_fit_overlay`, instead of a separate panel
  below the chart. Both linear and exponential fit annotations can show together for
  comparison.
- Files: `track_plots.py` (`add_fit_overlay` adds the stats annotation), `app.py` (drop
  the below-chart results panel; pass fit stats into the overlay).

## Guardrails
- Heavy/optional imports stay inside `build_dash_app`/callbacks; `app.py` top level only
  imports from `bfs2.analytics`. New grid dep is optional (`analytics` extra) and synced
  into the conda YAMLs via `scripts/sync_deps.py`.
- `customdata[0]` stays `track_id`. Lines never cross tracks / go out of timepoint order.
- SQL parametrized; only validated column names interpolated.
- Local commits only; do not push.
