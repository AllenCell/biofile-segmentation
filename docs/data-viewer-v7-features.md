# Data Viewer v7 — per-panel axes/color/binning, save full state, rail resize, MP4 scene+fps

> Status: PLAN (2026-06-16), branch `feat/data-viewer-polish` (LOCAL commits only).
> Implemented via `.claude/wf-data-viewer-v7.js`. Builds on v6.x (DashGridLayout panel grid,
> per-panel classifier control precedent, right-click metadata menu).

## Core rework

### F65 — Per-panel X and Y axis selectors
- Today X/Y are GLOBAL (`dv-x`/`dv-y`) and drive every panel. Make X and Y per-panel so
  each panel plots different values. Extend the `dv-panels` model entry from `{id, type}`
  to `{id, type, x, y, color_by, x_bin, y_bin}` (precedent: the per-panel classifier
  control already exists). New panels default their x/y/color from the current global
  controls; each panel's figure callback uses the PANEL's own x/y. Keep the global
  controls as the default-for-new-panels (and/or an "apply to all" convenience).

### F66 — Per-panel Color-by
- Color-by is currently global (applied to all plots). Make it per-panel (stored in the
  panel model, set via the right-click config menu, F67).

### F67 — Right-click CONFIG menu per panel
- Right-clicking a panel opens a config menu (extend the existing contextmenu/metadata
  panel) to set that panel's X, Y, Color-by, chart type, and binning. Changing any value
  updates that panel's entry in `dv-panels` and AUTO-REPLOTS. The metadata view stays
  available; the menu gains the config controls.

### F68 — Axis binning (percentile or absolute width) via right-click
- An axis (X or Y) opens UNBINNED. The right-click menu offers "Bin <axis> by …" with
  PERCENTILE (n quantile bins) or ABSOLUTE bin width; choosing it sets the panel's
  `x_bin`/`y_bin` ({mode: "none"/"percentile"/"absolute", value: n or width}) and replots
  binned. Implement a pure binning helper (numpy: `quantile` edges for percentile, `arange`
  for absolute) in `track_plots.py`; `build_figure` applies it (binned axis → grouped/agg
  display, e.g. box/violin/bar per bin or a binned histogram). `mode="none"` = today.
- Files: `track_plots.py` (binning helper + ChartSpec `x_bin`/`y_bin` + apply), `app.py`
  (right-click bin controls per panel).

## Save / share

### F69 — Save/Load captures FULL state; clarify Import/Export; surface the file path
- Save/Load must persist: panel LAYOUT (positions/sizes) + per-panel chart config (type,
  x, y, color_by, x_bin, y_bin, classifier) + the filter settings. (View-config extended.)
- Clarify the two pairs in the UI and docs:
  - **Save / Load** = NAMED presets persisted IN the project at
    `<project_root>/.data_viewer/presets.json` (stay with the dataset; pick by name).
  - **Export / Import** = write/read a SINGLE view config to a standalone `.json` FILE
    (under `<project_root>/.data_viewer/exports/`) to hand to a collaborator.
  Add a small caption/tooltip in the UI stating exactly where files are saved, and label
  the buttons unambiguously (e.g. "Save preset" / "Load preset" / "Export to file" /
  "Import from file").
- Files: `presets.py` (view-config schema for per-panel config; docstrings), `app.py`
  (serialize/restore per-panel config; labels + path caption).

## UI

### F70 — Filter rail: drag-the-edge resize
- The control rail is 3 fixed widths (a SegmentedControl). Add a draggable RIGHT EDGE so
  the user can drag to resize the navbar dynamically. Implement a thin drag handle on the
  navbar's right edge driven by a clientside callback that sets the AppShell navbar width
  from the drag (clamped to a sensible min/max). Keep the preset widths as quick options.
- Files: `app.py` (drag handle + clientside resize).

### F71 — MP4 filename includes scene + track id (+ source)
- The MP4 output name is `track_<id>_<feature>.mp4`; many projects have MULTIPLE scenes,
  so include the SCENE (and a source/dataset token) in the filename, e.g.
  `<scene>_track<id>_<feature>.mp4`. Files: `app.py` (filename builder).

### F72 — MP4 export FPS control
- The default ~30 fps plays too fast in presentations. Add an FPS NumberInput (default a
  slower value, e.g. 7–10) next to the Export-MP4 button; pass it into `export_track_movie`.
  Files: `app.py` (fps control), `track_movie.py` (already takes `fps`; lower the default).

## Workflow (`.claude/wf-data-viewer-v7.js`)
- **Phase 1 — Backend (parallel, disjoint)**: `track_plots.py` (F68 binning helper +
  ChartSpec x_bin/y_bin + apply); `presets.py` (F69 per-panel view-config + import/export
  docstrings); `track_movie.py` (F72 lower default fps; confirm fps wiring).
- **Phase 2a — App core (single app.py owner)**: F65/F66 per-panel x/y/color in the panel
  model + per-panel figure callbacks; F67 right-click config menu; F68 bin controls.
- **Phase 2b — App rest (single app.py owner, after 2a)**: F69 save/load full state +
  Import/Export labels + settings-path caption; F70 rail drag-resize; F71 MP4 filename
  scene+id; F72 MP4 fps control.
- **Phase 3 — Validate + review**: unit tests + ruff + mypy + lazy-import + `build_dash_app`
  build smoke. Review per-panel independence, binning correctness, save/load round-trip of
  per-panel config, rail resize, MP4 filename/fps.

## Guardrails
- Heavy imports inside `build_dash_app`/callbacks; `app.py` top level only from
  `bfs2.analytics`. DashGridLayout uses `items=`. `customdata[0]` stays `track_id`. SQL
  parametrized. New panel-model fields are back-compatible (old `{id,type}` entries load
  with defaulted x/y/color). Local commits only.
