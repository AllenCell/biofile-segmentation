# Data Viewer v6 — click-to-filter on all chart types, lineage free-zoom, parent pre-division volume, maximize-fit

> Status: PLAN (2026-06-15), branch `feat/data-viewer-polish` (LOCAL commits only).
> Implemented via `.claude/wf-data-viewer-v6.js`. Builds on v5.1.

## Bugs (all from testing v5.1)

### F57 — Click-to-filter only works on the main line chart + lineage node; trellis & scatter3d & extra panels do nothing
- Clicking a point on the MAIN chart when it is a line filters to that track (works), but
  clicking in a TRELLIS or SCATTER3D, or in any palette-added panel, does NOTHING. The
  click callbacks (`_isolate_on_click` on `dv-chart.clickData`; the
  `{type:dv-panel-graph}` panel click callback) exist, so the gap is per-chart-type:
  investigate why trellis/scatter3d clicks don't set `dv-tracks` and fix. Likely causes:
  the trellis `dragmode="pan"` (F56) swallows single-click `clickData`; scatter3d needs
  `clickmode="event"`/customdata not reaching `selection_to_track_ids`; or the trellis
  subplot traces' customdata isn't read. Result must be: clicking a point in ANY chart
  type (line/scatter/line+markers/trellis/scatter3d) in ANY panel (main `dv-chart` OR a
  `dv-panel-graph` panel) filters to that track (sets `dv-tracks`) and pushes to napari.
- Files: `track_plots.py` (ensure trellis/scatter3d traces carry `customdata[0]=track_id`
  and remain clickable under pan; set clickmode where needed), `app.py` (click→filter for
  every panel/type).

### F58 — Lineage zoom snaps back; cannot zoom out
- Zooming out on the lineage constantly re-zooms back to one level and won't let the user
  zoom out. The figure forces explicit `xaxis.range`/`yaxis.range` on EVERY `_update_lineage`
  rerun, overriding the user's manual zoom despite `uirevision`. Fix: apply the fitted
  focus ranges ONLY on a genuine focus change (scene change, a node click that sets a new
  selection, or "Reset zoom") — NOT on incidental reruns (`dv-store-rev`, `dv-panels`,
  classifier change). On incidental reruns, return the figure WITHOUT forcing ranges (no
  explicit range + autorange off conflict) so `uirevision` preserves the user's pan/zoom
  and they can freely zoom out. Reset zoom re-fits.
- Files: `app.py` (`_update_lineage` — conditional framing via `ctx.triggered`), `lineage.py`
  (let the builder omit explicit ranges when not focusing; keep uirevision).

### F59 — Dividing parent node must show its volume BEFORE division
- The lineage parent (division) node tooltip should show the parent's volume just BEFORE
  it divides (its LAST-frame volume), not the per-track mean. `division_volume_conservation`
  already computes the parent's last-frame volume internally — expose a parent→pre-division
  volume map (or include it in the conservation result) and show "volume before division =
  … µm³" on the dividing parent node. Files: `track_data.py` (parent pre-division volume),
  `lineage.py` (parent-node tooltip), `app.py` (wire it).

### F60 — Maximizing a panel (trellis filtered to one track) must fill the window
- Maximizing a trellis filtered to one track does not resize it to the full maximized
  window — it keeps the small fixed trellis dimensions. The trellis figure height is
  fixed (`rows*panel_height`); when maximized the panel/graph should fill the viewport.
  Fix: when a panel is maximized, the graph should use responsive/full-height sizing (the
  maximized panel's `dcc.Graph` style → full height; for the trellis, allow the figure to
  fill rather than the fixed small height when maximized). Files: `app.py` (maximize chrome
  → full-size graph), `track_plots.py` if the trellis needs a "fill" mode when maximized.

### F61 — X-axis label cut off in the multi-panel (grid) view
- In the 4-panel grid the panels are small and the X-axis title is clipped/not shown
  (F44's automargin helps full-size but not in small grid panels). Ensure the X title
  renders in small panels: `xaxis automargin=True` (confirm applied to ALL builders incl.
  trellis), avoid a too-large/fixed bottom margin that eats short panels, and give the
  panel `dcc.Graph` a min-height so there's room for the axis title. Files:
  `track_plots.py` (automargin on every builder; sane margins), `app.py` (panel graph
  min-height).

## Workflow (`.claude/wf-data-viewer-v6.js`)
- **Phase 1 — Backend (track_plots, lineage, track_data)**: F57 trellis/scatter3d
  clickable + customdata; F58 lineage builder omits forced ranges when not focusing
  (keep uirevision); F59 parent pre-division volume; F60 trellis fill-when-maximized.
- **Phase 2 — App (single app.py owner)**: F57 unified click→filter for all panels/types;
  F58 conditional lineage framing (only on focus-change triggers); F59 wire parent volume;
  F60 maximize → full-size graph sizing.
- **Phase 3 — Validate + review**: unit tests + ruff + mypy + lazy-import + `build_dash_app`
  build smoke. Review the click coverage, lineage free-zoom, parent volume, maximize-fit.

### F62 — MP4 export hangs the viewer on full-volume lattice data (post-v6)
- `export_track_movie` reads the FULL per-timepoint volume (e.g. (996,917,958) ≈ 1.6 GB)
  for up to `MAX_EXPORT_FRAMES=600` frames and MIP-projects the whole thing, run
  SYNCHRONOUSLY in the Dash callback → the pywebview window freezes (the repeated
  `_dash-update-component` POSTs are just the heartbeat while it churns), and the
  `(996,917,958)` "unusual shape" warning fires per frame.
- Fix (`track_movie.py` + `app.py`):
  1. Per-frame ROI: crop to a window around the track's centroid (from the centroid
     columns) before normalize/projection so the per-frame compute after the (unavoidable)
     file read is small; handle the (Z,Y,X) shape robustly (no per-frame reorder warning
     spam).
  2. Bound the work: default to a sane frame cap and SUBSAMPLE long tracks to ~a target
     frame count (e.g. ≤150) with a `log()`/status note, instead of 600 full-volume reads.
  3. Run the export as a BACKGROUND job (daemon thread / non-blocking) with a progress
     indicator (e.g. dcc.Interval polling a status file/store) so the viewer stays
     responsive; surface the output path on completion and the real error on failure
     (never a silent hang).
- Files: `track_movie.py` (ROI crop + subsample + robust shape + progress hook),
  `app.py` (background export + progress/status UI + error surfacing).

## Guardrails
- Heavy imports inside `build_dash_app`/callbacks; `app.py` top level only from
  `bfs2.analytics`. `customdata[0]` stays `track_id`. SQL parametrized. Local commits only.
