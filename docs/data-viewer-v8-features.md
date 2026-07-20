# Data Viewer v8 — layout/black-box fix, maximize fill, fit recalc, heartbeat crash, polling spam

> Status: PLAN (2026-06-16), branch `feat/data-viewer-polish` (LOCAL commits only).
> Implemented via `.claude/wf-data-viewer-v8.js`. Fixes regressions/issues from v6.2/v7 testing.

## Bugs

### F73 — Big black box at top spanning the rail height; figures pushed to the bottom (must scroll)
- A large black/dark box appears in the top area spanning the full height of the left filter
  rail, and the plot figures are pushed to the bottom (the user must scroll to see them) — the
  main layout is broken (regression from v6.2 fill-cell sizing / v7). Investigate the
  `AppShellMain` + grid container + navbar layout by building the app and inspecting the
  layout tree for a full-height/dark element or a too-tall container at the top (candidates:
  the F63 `draggableChildStyle`/full-height containers, the rail resizer, the maximize chrome,
  or a panel/graph with no height bound). FIX so the plot grid sits at the TOP and fills the
  main area (no black box, no scroll-to-see-figures). Files: `app.py`.

### F74 — Expanding (maximize) a plot doesn't fill the XY window / auto-resize
- Maximizing a panel no longer fills the full window (regression). Re-fix so a maximized panel
  occupies the full main area (full-height graph + autosize figure), consistent with F60.
  Files: `app.py` (maximize chrome / sizing), `track_plots.py` if the fill_height path regressed.

### F75 — Regression fit not recalculated when switching timepoint → absolute time (min/hours)
- After fitting, toggling the X-units (Frames ↔ Minutes/Hours) does NOT recompute the fit, so
  the overlaid fit line/slope is stale (computed on the old-unit X). Recompute (or invalidate)
  the fit when the X-units/interval change: re-run the fit on the current retained selection in
  the new units, or clear the fit so it's not shown stale. Files: `app.py` (fit store keyed to
  units; recompute on `dv-x-units`/interval change).

### F76 — Selected datapoints not retained across Clear-fit/re-fit
- The lasso selection (`dv-fit-selection`) is not retained, so after "Clear fit" the user can't
  re-fit the SAME points without re-lassoing. Persist the selected (x, y) robustly so Fit
  linear/exponential operate on the retained selection until a NEW selection is made; "Clear
  fit" removes the fit overlay but KEEPS the selection. Files: `app.py`.

### F77 — Heartbeat write crashes with PermissionError [WinError 32] (500)
- `_atomic_write_json` does a bare `os.replace(tmp, path)` which on Windows / the mapped F:
  drive fails with `PermissionError [WinError 32] (file in use by another process)` when the
  napari poll or AV briefly holds the heartbeat file → the heartbeat callback returns HTTP 500.
  Fix `_atomic_write_json` to RETRY `os.replace` a few times with a tiny backoff on
  PermissionError (and clean up the temp file on give-up), and make `write_heartbeat` / the
  `_emit_heartbeat` callback TOLERATE a failed write (never raise / never 500 — a missed
  heartbeat is harmless). Files: `bfs2/visualization/ipc.py`, `app.py` (`_emit_heartbeat`).

### F78 — Constant polling + warning console spam
- The console is flooded by (a) the 1 s `dv-napari-poll` Interval (+ heartbeat) POSTing every
  second, and (b) `dask_loaders.py:152` printing "Detected unusual shape … may need dimension
  reordering" per volume read (every MP4 frame). Reduce: raise `dv-napari-poll` to ~3–5 s (and
  keep heartbeat at a sane cadence); throttle the "unusual shape" warning to ONCE per distinct
  shape (or downgrade to debug) so it doesn't spam per frame. Files: `app.py` (interval),
  `bfs2/visualization/dask_loaders.py` (warn-once).

## Workflow (`.claude/wf-data-viewer-v8.js`)
- **Phase 1 — Backend (parallel, disjoint)**: `ipc.py` (F77 atomic-write retry + tolerate);
  `dask_loaders.py` (F78 warn-once for the unusual-shape message). Unit tests.
- **Phase 2 — App (single app.py owner)**: F73 layout/black-box + figures-at-top; F74 maximize
  fill; F75 fit recalc on units; F76 selection retention; F78 interval cadence; tolerate
  heartbeat write in `_emit_heartbeat`.
- **Phase 3 — Validate + review**: unit tests + ruff + mypy + lazy-import + `build_dash_app`
  build smoke. Review the layout (no full-height dark element; grid at top), maximize fill,
  fit-recalc-on-units, selection retention, heartbeat-never-500, reduced polling.

## Guardrails
- Heavy imports inside `build_dash_app`/callbacks; `app.py` top level only from
  `bfs2.analytics`. DashGridLayout uses `items=`. Local commits only.
