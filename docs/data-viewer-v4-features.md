# Data Viewer v4 — layout drag/maximize, lineage default+zoom, classifier selection

> Status: PLAN (2026-06-15), branch `feat/data-viewer-polish` (LOCAL commits only).
> Implemented via `.claude/wf-data-viewer-v4.js`. Builds on v3/v3.1 (DMC AppShell +
> dash-dynamic-grid-layout panel grid, lineage dendrogram, tracking features).

## Bugs

### F35 — Any panel must be draggable/resizable anywhere (lineage can't move)
- The primary panels (incl. the lineage tree, top-right) live in a SEPARATE grid
  (`dv-grid`) from palette-added panels (`dv-grid-extra`) — that split (done for
  REVIEW-MED4) means you can't drag the lineage to a bottom slot. Unify into ONE
  draggable/resizable `DashGridLayout` so EVERY panel (lineage included) can be moved
  and resized anywhere — WITHOUT the primary chart/lineage graphs going blank on
  add/remove (the MED4 concern): keep panel graph ids stable and ensure each panel's
  figure callback re-fires after a layout/items change (seed figures or trigger on
  panel-set change), so unifying the grid doesn't reintroduce blank graphs.

### F37 — Lineage default = filtered tracks' subtrees only; zoom is broken
- The lineage opens showing the COMPLETE tree for the whole timelapse. It should open
  ZOOMED OUT showing ONLY the parent+daughter subtrees of the tracks currently in the
  filter (the union of those tracks' lineages), fitted to view. Fix zoom in/out
  (mouse-wheel scrollZoom + a reset-to-fit); the current focus/zoom is broken. When no
  track filter is set, fall back to the full tree (or a capped overview), zoomed to fit.
- Files: `lineage.py` (subgraph + union-subtree bounds for a SET of tracks; fit-to
  bounds), `app.py` (drive the lineage from the filtered track set; scrollZoom + reset).

### F39 — No way to choose which classifier predictions are used
- There are several `classifier_predictions/<run>/` results; discovery silently picks
  the NEWEST. Add a "Classifier" selector listing the available runs (name + timestamp)
  so the user chooses which prediction set drives `predicted_class`/`confidence`. Default
  to newest but make it explicit.
- Files: `track_data.py` (`list_prediction_sources(project_root)` → name→path; select a
  source by name when merging), `app.py` (Classifier Select control).

## Features

### F36 — Open with "Add panel" buttons at the top (not all panels/options expanded)
- Replace the cluttered default (all panel options open) with a clean TOP toolbar of
  "Add panel" buttons (one per plot type, or an "Add ▾" menu). The view starts from the
  saved default layout (or empty) and panels are added from the top toolbar.
- Files: `app.py` (top toolbar; palette compaction).

### F38 — Click a panel to MAXIMIZE (1-panel view); close to restore the layout
- Clicking a panel's maximize control expands it to a single full-view panel; a close
  (✕) button at the top of the maximized view restores the previously-configured
  (e.g. 4-panel) layout. Implemented by toggling a "maximized panel id" in a store and
  hiding the grid / showing one full-size panel while maximized.
- Files: `app.py`.

### F40 — Compare classifiers side-by-side (per-panel prediction source)
- Be able to view DIFFERENT classifier predictions in side-by-side trellis (or any) panels
  to compare. Support merging MULTIPLE selected classifier runs, exposing a per-run class
  column (e.g. `predicted_class` for the primary + `class__<run>` / `conf__<run>` for each
  selected run), so a panel can color/facet by a chosen run's class. Each panel gets a
  "Classifier" choice; two trellis panels colored by two different runs compare results.
- Files: `track_data.py` (merge multiple selected prediction sources → per-run class
  columns), `track_plots.py`/`app.py` (per-panel color-by a chosen run's class column).

## Workflow (`.claude/wf-data-viewer-v4.js`)
- **Phase 1 — Backend (parallel, disjoint)**: `track_data.py` (F39 list/select + F40
  multi-source merge with per-run class columns); `lineage.py` (F37 filtered-subtree
  subgraph + fit-to-bounds + zoom helpers). Unit tests each.
- **Phase 2a — App layout (single app.py owner)**: F35 unified draggable grid (no blank
  graphs), F36 top Add-panel toolbar, F38 maximize/restore.
- **Phase 2b — App data (single app.py owner, after 2a)**: F39 classifier selector,
  F40 per-panel classifier comparison, F37 lineage default-filtered + zoom wiring.
- **Phase 3 — Validate + adversarial review**: unit tests + ruff + mypy + lazy-import
  smoke + a build smoke (build_dash_app against a synthetic store, since component
  construction errors like the DashGridLayout `items` bug are invisible to pure-helper
  tests). Review for blank-graph regressions, lineage zoom correctness, and
  classifier-merge fan-out.

## Guardrails
- Heavy/optional imports stay inside `build_dash_app`/callbacks; `app.py` top level only
  imports from `bfs2.analytics`. `customdata[0]` stays `track_id`. SQL parametrized;
  validated columns only. Per-run class columns must not fan out the row count.
- Local commits only; do not push.
