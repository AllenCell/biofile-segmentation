# Data Viewer v6.2 — panels fill their cells; "Even split" tiler

> Status: PLAN (2026-06-15), branch `feat/data-viewer-polish` (LOCAL commits only).
> Implemented via `.claude/wf-data-viewer-v6.2.js`. Builds on v6.x (DashGridLayout panels).

## F63 — Panels must fill their grid cell (no grey bars)
- In the multi-panel grid, plot graphs don't fill their cell — grey bars/gaps remain where
  the figure is smaller than the `DashGridLayout` item. Make each panel's `dcc.Graph` fill
  its cell: `style={"height": "100%", "width": "100%"}`, `config` `responsive: True`, the
  `DraggableWrapper`/panel container `flex: 1 1 auto` + full height, and figures should
  AUTOSIZE (no fixed pixel height) so they expand to the cell. Exception: the trellis keeps
  its fixed-panel scroll behavior, but its container should still fill the cell width and
  scroll within it (no surrounding grey). Confirm via the build smoke + visual sizing props.

## F64 — "Even split" button: equally tile all configured panels
- Add a button next to "Add panel" that re-lays-out the grid so ALL currently-configured
  panels evenly share the view (maximize per-panel area): 1 → full; 2 → halves; 3 → thirds
  (or 2+1); 4 → 2×2 quadrants; 5/6 → 3×2 / 2×3; N → a near-square grid. A pure helper
  `even_tile_layout(panel_ids, cols=GRID_COLS, total_rows=...) -> itemLayout` computes the
  x/y/w/h for each panel id (full 12-col width budget, rows split evenly), and the button
  sets `dv-grid.itemLayout` (and `currentLayout`) to it. Works for the 2/4/6-panel configs.

## Workflow (`.claude/wf-data-viewer-v6.2.js`)
- **Phase 1 — App (single app.py owner)**: F63 fill-cell graph/container sizing; F64
  `even_tile_layout` pure helper + an "Even split" button wired to set the grid layout.
- **Phase 2 — Validate + review**: unit tests for `even_tile_layout` (1/2/4/6 panels →
  full-width budget, even rows, no overlap), ruff + mypy, lazy-import, and a `build_dash_app`
  build smoke. Review: panels fill cells, even-split tiles 2/4/6 correctly, no overlap.

## Guardrails
- Heavy imports inside `build_dash_app`/callbacks; `app.py` top level only from
  `bfs2.analytics`. DashGridLayout uses `items=`. Local commits only.
