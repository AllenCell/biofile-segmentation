# Data Viewer v2 — Feature & Bug Plan

> Status: PLAN (2026-06-15), branch `feat/data-viewer-polish`. Implemented via the
> dynamic workflow `.claude/wf-data-viewer-v2.js`. The viewer is a Dash Mantine
> Components app (dark AppShell) in a pywebview window, paired with a napari window
> over file-based IPC. Data layer: `bfs2/analytics/track_data.py` (DuckDB merge of
> features + tracking LUT + classification). Figures: `bfs2/analytics/track_plots.py`.
> UI/callbacks: `bfs2/ui/dashboard/app.py`. napari glue: `bfs2/visualization/`.

This plan turns the latest batch of requests into discrete items (F1–F12) with an
interpretation, an approach, the files touched, and how each is validated. Items
are grouped so each source FILE has a single owner per workflow phase (no parallel
edits to the same file).

## Bugs (fix first — quick, high value)

### F4 — Default Y axis = nuclear volume (µm³)
- Default the Y `MultiSelect` to the column matching `gpu_volume_um3` (e.g.
  `gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop`). Match by
  substring (`gpu_volume_um3`) so it works regardless of the preprocessing suffix
  (`AttenuationCorrected` vs not); fall back to the first numeric column.
- Files: `track_plots.py` (a `pick_default_y(numeric_cols)` pure helper) + `app.py`
  (use it for the `dv-y` default).

### F5 — Right-click menu doesn't open
- The right-click metadata menu added in the prior pass never opens. Likely the
  clientside `contextmenu` listener isn't attached to the graph (Dash re-renders the
  graph div; the listener must be (re)bound, and `preventDefault` called). Rework so
  right-click over `dv-chart` reliably opens a DMC `Menu`/`Popover` anchored at the
  cursor showing the nearest/last-hovered point's metadata. Track last hover via a
  `dcc.Store` fed by the graph `hoverData` so the menu always has a point.
- Files: `app.py`.

### F8 — MP4 export: left image panel is black
- The synced feature plot renders but the orthogonal image panel is black → the
  volume provider returns an empty/None image. Diagnose `_build_volume_provider` /
  `provider(scene, t)` (`track_movie.py`): the raw volume isn't being loaded for the
  resolved scene (wrong raw dir, scene-folder mismatch, or a silent load failure).
  Reuse the same scene→folder resolution as napari and the shared loader so the raw
  image actually loads; if a channel/contrast issue, normalize for display.
- Files: `track_movie.py` (+ `app.py` if the raw/mask dirs passed are wrong).

### F9 — Trellis lines connect points from DIFFERENT tracks
- When faceting by `predicted_class` (not `track_id`), a facet contains many tracks
  and the line currently connects across them. Lines must connect ONLY points of the
  SAME track. Fix `_build_trellis` to always draw one continuous x-sorted line PER
  TRACK within each facet, regardless of the facet column. (Faceting by track is the
  default; faceting by class must still group lines by track inside each class facet.)
- Files: `track_plots.py`.

### F11 — Export HTML does nothing / unclear output location
- The Export HTML button doesn't produce anything. Make it reliably (a) trigger a
  browser download of a standalone interactive HTML of the current chart, AND (b)
  write the file to a known location: `<project_root>/visualizations/exports/`
  (timestamped). Add optional PNG/SVG static export (via `kaleido`; degrade with a
  clear message if `kaleido` is absent). A small status line reports the written path.
- Files: new `bfs2/analytics/figure_export.py` (pure: figure(s) → bytes/paths) +
  `app.py` (wire button + status). Add `kaleido` to the `analytics` extra (optional).

## Features

### F1 + F3 — More feature filters (incl. a "merged object" filter)
- Generalize the existing add-a-numeric-range-filter so ANY numeric feature column is
  filterable (the full feature list, searchable), and surface a few common ones
  (volume, mean intensity) by default. Add categorical include-filters for any
  low-cardinality string column (not just `predicted_class`).
- "Merged object filter": INTERPRETATION (flagged for confirmation) — there is no
  explicit `merged` column in the current feature schema, so this is implemented as a
  first-class numeric range filter on whichever column represents merges/merge-score
  if present (auto-detected by name containing `merge`), otherwise it is covered by
  the generalized per-feature range filters above. **If "merged" means a specific
  column, name it and it gets a dedicated slider.**
- Files: `track_data.py` (already has `FilterSpec`/`_where`/`column_range`; add
  categorical-include support if missing) + `app.py` (controls).

### F2 — "Sort by Y feature" button
- A button that sorts the data table by the current primary Y feature (desc by
  default, toggle asc/desc). Drives `get_table_page(order_by=…)`.
- Files: `app.py` (+ `track_data.get_table_page` already supports `order_by`).

### F6 — 3D spatial selection + nearest-neighbours → cross-filter plots & napari
- Add a 3D scatter (Plotly `scatter3d`) of track centroids (per-track mean centroid,
  or centroid at a chosen timepoint) colored by class/track. NOTE: Plotly 3D does NOT
  support box/lasso `selectedData`; selection is CLICK-based. Clicking a point selects
  that track; a "± N nearest neighbours" control expands the selection to the K
  spatially-nearest tracks (KNN on centroids). The resulting track set drives the
  other plots (sets `dv-tracks`) and is pushed to napari.
- Reverse direction ("use the spatial 3D viewer to set the other plots"): add a
  napari→dashboard IPC channel — napari writes a `selection.json` (selected track
  ids) that the dashboard polls and applies to `dv-tracks`. (Dashboard→napari already
  exists; this adds the return path.)
- Files: `track_data.py` (`get_track_centroids_3d`, `nearest_neighbor_tracks`),
  `track_plots.py` (`build_scatter3d`), `ipc.py` (napari→dashboard selection
  read/write), `app.py` (3D chart type, NN control, poll + cross-filter).

### F7 — Interactive lineage tree → combined parent/daughter trellis + napari
- New "Lineage" view: build an interactive tree figure from the lineage graph
  (`load_lineage_graph_from_json` / `tracking_data.json`; the project has
  `tracked/.../lineage_trees/`). Nodes carry track ids as customdata. Clicking a
  parent→daughter node selects the parent AND daughter tracks → the trellis updates to
  show them together (combined), and they are pushed to the napari 3D viewer to play
  through time. Replaces the static "export tree as SVG" with an in-app interactive
  version.
- Files: new `bfs2/analytics/lineage.py` (`load_lineage`, `build_lineage_tree_figure`,
  `parent_daughter_group(graph, track_id)`), `app.py` (Lineage view + click handler).

### F10 — Box-select → fit regression (linear/exponential) with R² + coefficients
- When the user box-selects points on a track, the right-click menu offers "Fit
  linear" / "Fit exponential". Fit on the selected (x, y) points, overlay the fit
  curve on the chart, and report R², coefficients, the equation, and n in a results
  panel.
- Files: new `bfs2/analytics/regression.py` (`fit_linear`, `fit_exponential` →
  dict with `r2`, `coeffs`, `equation`, `n`, residual metrics), `track_plots.py` (fit
  overlay trace), `app.py` (menu actions + results panel).

### F12 — Save / load filter presets
- Top-bar buttons to save the current filter/chart configuration as a named preset and
  load/delete presets, persisted as JSON under `<project_root>/.data_viewer/presets.json`.
- Files: new `bfs2/analytics/presets.py` (`save_preset`, `load_presets`, `delete_preset`)
  + `app.py` (preset Select + Save/Load/Delete buttons that read/apply the controls).

### F13 — Trellis: fixed-size panels in a configurable grid, scroll for more
- Trellis panels must NOT compress to fit. Use a fixed COLUMN count (config value,
  default 6) and a fixed per-panel height; the figure height grows with the number of
  rows (`ceil(n_facets / cols) * panel_height`) so each panel keeps a constant size,
  and additional panels are reached by the right-side vertical scroll rather than being
  squeezed. Expose the grid config (columns, and panels-per-view like 8×6) as a control;
  the per-view default is 8 rows × 6 cols.
- Files: `track_plots.py` (`ChartSpec.trellis_cols` + `panel_height`; `_build_trellis`
  sets `fig` height from row count, fixed column count) + `app.py` (a "Trellis columns"
  control; ensure the chart container scrolls and does not shrink panels).

## Workflow structure (`.claude/wf-data-viewer-v2.js`)
- **Phase 1 — Backend (parallel, disjoint files)**: `track_data.py`, `track_plots.py`
  (F4/F9/F6-3D/F10-overlay), `track_movie.py` (F8), `ipc.py` (F6 reverse channel),
  new `regression.py` (F10), `lineage.py` (F7), `presets.py` (F12), `figure_export.py`
  (F11). Each with unit tests.
- **Phase 2a — App core (single app.py owner)**: F4, F2, F1/F3, F5, F11 wiring, F12,
  F8 wiring.
- **Phase 2b — App interactive (single app.py owner, after 2a)**: F6 (3D + NN +
  cross-filter + napari poll), F7 (lineage view), F10 (regression menu).
- **Phase 3 — Validate + adversarial review**: unit tests + ruff + mypy + lazy-import
  smoke; review for crashers, contract drift, and the specific complaints above.

## Constraints / guardrails
- Keep all heavy/optional imports (dash, dmc, iconify, ag-grid, plotly, kaleido) INSIDE
  `build_dash_app`/callbacks; `app.py` top level imports only from `bfs2.analytics`.
- `customdata[0]` stays `track_id` (selection→napari contract).
- Lines never connect points out of timepoint order or across different tracks.
- SQL stays parametrized; only validated column names are interpolated.
- New deps optional and in the `analytics` extra only; degrade with clear messages.
- Every new function gets a unit test (CI lacks dash/dmc, so app-layer tests cover
  pure helpers only).

## v2.1 — QC / outlier filtering & 3D playback (staged: `.claude/wf-data-viewer-v2.1.js`)

> Runs AFTER v2 (shares `track_data.py`/`track_plots.py`/`app.py`). The "merged object
> filter" (F1) is now resolved as the outlier rule F14.

### F14 — Merged-object outlier filter (median-volume rule, customizable)
- A QC filter that flags objects whose volume is an outlier relative to the **median
  object volume**: `volume > N × median(volume)` (merged/over-segmented), with a
  customizable multiplier `N` (slider, default ~2.5) and an optional lower bound
  (`volume < median / N`). The discriminator column defaults to the µm³ volume column.
- Backend: `track_data` computes the median (a `column_median(col, spec)` helper) and
  applies the rule in `_where`; `FilterSpec` gains `outlier_col`, `outlier_factor`, and
  a direction (above / below / both).

### F15 — Minimum track-length slider
- Filter out short tracks: a slider for minimum track length (number of timepoints).
  Backend: `FilterSpec.min_track_length`; `_where` restricts to
  `track_id IN (SELECT track_id FROM merged [scene] GROUP BY track_id HAVING COUNT(*) >= ?)`.

### F16 — QC mode (exclude vs show-only) + export outliers to CSV
- Each QC filter (outlier rule, short tracks) has a toggle: **Exclude** them, or **Show
  only** them (invert) — so the same tool QCs the data either way.
- An "Export outliers (CSV)" button writes: (a) the short-track list, and (b) the
  track+timepoint rows above the outlier rule, to CSV under
  `<project_root>/visualizations/exports/` (or `qc/`). Backend query in `track_data`;
  wiring + button in `app.py`.

### F17 — 3D plot: rotate/zoom, play through time, zone selection
- The `scatter3d` view is natively rotatable/zoomable (Plotly). Add a **timepoint
  slider + Play** control that updates the 3D positions over time (object centroids at
  `t`). Since Plotly 3D has no box/lasso, provide **zone selection** via x/y/z range
  sliders (a 3D bounding box): tracks whose centroid falls in the zone are selected and
  cross-filter the other plots + napari. Click-select + NN (F6) remains.
- Files: `track_plots.py` (per-timepoint 3D frame / playback support), `track_data.py`
  (`tracks_in_zone(bounds)`), `app.py` (time slider/Play, zone range sliders, wiring).
