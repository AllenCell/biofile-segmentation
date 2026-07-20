# Data Viewer Redesign — Polished Plotly/Dash Analytics App

> Status: PLAN (2026-06-14). Target: a genuinely polished, dark-themed, filter-rich
> interactive Data Viewer to replace the current bare `dcc`-only layout.
> Framework decision (locked): **Dash Mantine Components (DMC 1.x, Mantine 7)** +
> `dash-iconify` + `dash-ag-grid` for the data table.

## 1. Why this redesign

The first cut (PR #467) shipped a functional but visually bare viewer:

- Plain `html.Div` + stacked `dcc.Dropdown` controls (generic react-select look), white
  background, no theme, no spacing system.
- **No real filtering.** You can pick a scene and a track subset, nothing else — no
  numeric range filters, no class include/exclude, no timepoint window.
- No at-a-glance stats, no data table, no multi-feature comparison.
- Bugs (now fixed in this branch): timestamped features CSV not discovered; nested
  `tracked/<run>/<scene>/` LUT not discovered (→ "no data for the current selection");
  whole-project `rglob` for predictions made discovery take ~30 s on a mapped drive;
  `merged` was a VIEW that re-parsed the wide CSV on every query (~25 s/interaction).

This document specifies the target design and a validation plan, and is the contract the
implementation workflow follows.

## 2. Fixes already landed on this branch (pre-redesign)

These are done and verified against the real project `F:\Lattice_20260220_AICS61_H2B`:

- `_resolve_features`: also matches `<source>_features[_<timestamp>].csv`, excludes
  `cp_features_*`, newest wins. (`bfs2/analytics/track_data.py`)
- LUT discovery: `tracked/` `rglob("object_id_to_track_id.csv")` (handles
  `tracked/<run>/<scene>/`). Now finds 2102 tracks on the real dataset.
- `_resolve_predictions`: scoped to `classifier_predictions/`/`classification/`/`predictions/`
  + project root, not whole-project rglob. Discovery 30 s → 0.5 s.
- `merged` materialized as a TABLE (parse once), not a VIEW.
- Dark Plotly theme (`plotly_dark` + custom palette) in `track_plots.py`.

## 3. Target architecture

```
dmc.MantineProvider(forceColorScheme="dark", theme=BFS_THEME)
└── dmc.AppShell  (header + left navbar/control rail + main)
    ├── AppShellHeader: logo ◳ + "BFS Data Viewer" + live status pill + theme toggle
    ├── AppShellNavbar (width ~320, collapsible via Burger on small windows):
    │     Accordion / Stack of control sections:
    │       • Data:    Scene (Select), Tracks (MultiSelect, searchable, "all if empty")
    │       • Chart:   Type (SegmentedControl), X (Select), Y (MultiSelect multi-feature),
    │                  Color by (Select), Facet by (Select)
    │       • Filters: Class include (MultiSelect chips), Timepoint (RangeSlider),
    │                  per-numeric-feature RangeSliders (added on demand from a
    │                  "Add filter" Select), Confidence (RangeSlider 0–1)
    │       • Actions: Visualize in napari, Export HTML, Export MP4, Reset filters
    ├── AppShellMain:
    │     • Stats row: dmc.SimpleGrid of dmc.Card KPIs
    │         (objects, tracks, timepoints, mean/median of primary Y)
    │     • dmc.Card wrapping dcc.Graph (dark, height ~62vh)
    │     • dmc.Card wrapping dash_ag_grid.AgGrid (ag-theme-quartz-dark) of the
    │       current filtered selection (sortable, paginated, CSV export)
    └── dcc.Interval (heartbeat), dcc.Download x2, dcc.Store (filter state)
```

All existing component `id`s are preserved (`dv-scene`, `dv-chart-type`, `dv-x`, `dv-y`,
`dv-color`, `dv-facet`, `dv-tracks`, `dv-chart`, `dv-napari-btn`, `dv-export-btn`,
`dv-mp4-btn`, `dv-download`, `dv-download-mp4`, `dv-mp4-status`, `dv-heartbeat`) so the
existing callbacks and tests keep working; new ids are added for the new controls.

### DMC 1.x API anchors (verified via context7)

- `dmc.MantineProvider(forceColorScheme="dark", theme={...}, children=...)`
- `dmc.AppShell([...], header={"height":60}, navbar={"width":320,"breakpoint":"sm","collapsed":{"mobile":True}}, padding="md", id="appshell")`
- `dmc.Select(searchable=True, clearable=False, data=[{"label","value"}], value=...)`
- `dmc.MultiSelect(searchable=True, clearable=True, data=[...], value=[])`
- `dmc.RangeSlider(min=, max=, step=, value=[lo,hi], marks=[...])`
- `dmc.SegmentedControl(data=[...], value=...)`
- `dmc.Card / dmc.Paper / dmc.SimpleGrid / dmc.Stack / dmc.Group / dmc.Title / dmc.Text / dmc.Badge`
- `from dash_iconify import DashIconify`
- Burger collapse callback toggles `appshell.navbar.collapsed.mobile`.

## 4. Feature inventory (all four buckets — locked)

### 4.1 Numeric range filters
- An "Add filter" `Select` lists numeric feature columns; choosing one appends a labeled
  `RangeSlider` (min/max from `store.column_range(col)`), with live value text.
- Filters compose (AND) and apply to **every** chart, the stats cards, the data table,
  and the track set pushed to napari.
- `Confidence ≥` is a built-in numeric filter when predictions exist.

### 4.2 Class / category filters
- `predicted_class` include MultiSelect (chips). Empty = all.
- Timepoint `RangeSlider` (min/max from data).
- Any low-cardinality categorical column can be added as an include filter.

### 4.3 Live stats + data table
- KPI cards recomputed on every filter change: n objects, n tracks, n timepoints,
  mean & median of the primary Y feature (and per-class counts when available).
- `dash-ag-grid` table of the filtered rows: sortable, filterable, paginated, dark theme,
  built-in CSV export. Columns = id/scene/timepoint/track + selected features.

### 4.4 Multi-feature & layout polish
- Y is a MultiSelect: 1 feature = single trace; ≥2 = overlaid/faceted comparison
  (and small-multiples option). Optional dual-axis for exactly 2.
- Light/dark toggle (defaults dark) via Mantine color scheme switch.
- Collapsible sidebar (Burger) for a wide chart.
- "Reset filters" button. Filter state persisted in a `dcc.Store` so it survives
  chart-type switches.

## 5. Backend changes (`bfs2/analytics/track_data.py`)

Add a declarative filter contract and apply it in one place:

```python
@dataclass(frozen=True)
class FilterSpec:
    scene: str | None = None
    track_ids: tuple[int, ...] = ()
    classes: tuple[str, ...] = ()
    timepoint_range: tuple[float, float] | None = None
    numeric_ranges: tuple[tuple[str, float, float], ...] = ()  # (col, lo, hi)
    min_confidence: float | None = None
```

- `TrackDataStore._where(spec) -> (sql: str, params: list)` — builds a parametrized WHERE
  from a `FilterSpec` (validates every column name via `_validate_column_names`).
- All query methods (`get_track_timeseries`, `get_feature_distribution`,
  `get_class_proportions`, new `get_table_page`, new `summary_stats`) accept an optional
  `FilterSpec` and AND it into their WHERE. Back-compat: existing `scene`/`track_ids`
  kwargs keep working (internally folded into a `FilterSpec`).
- `column_range(col) -> (min, max)` for slider bounds.
- `summary_stats(y, spec) -> dict` (n_objects, n_tracks, n_timepoints, mean, median).
- `get_table_page(columns, spec, limit, offset, order_by) -> DataFrame`.
- Keep everything parametrized; **no f-string interpolation of user values** (only of
  validated column names, as today).

## 6. Plotting (`bfs2/analytics/track_plots.py`)
- Dark theme via `_apply_theme` (done). Extend `build_figure`/`ChartSpec` to accept a list
  of Y columns for multi-feature overlay/compare; add optional dual-axis path.
- Keep `customdata=[track_id]` on selectable types so click/lasso→napari still works.

## 7. Dependencies (`pyproject.toml [analytics]`, `install/requirements/requirements-ci.txt`)
- `dash-mantine-components>=1.1` (Mantine 7 / DMC 1.x — needs `dash>=2.18`, already pinned)
- `dash-iconify>=0.1.2`
- `dash-ag-grid>=31`
- All imported lazily inside `build_dash_app` / `launch.py` so the Streamlit tab and the
  rest of BFS2 never hard-depend on them; missing → clear install message in the panel.

## 8. Validation plan

### 8.1 Static (must pass before commit)
- `pytest -m "unit and not gpu" tests/test_track_data.py tests/test_track_plots.py tests/test_ui/` green.
- New unit tests:
  - `FilterSpec` → WHERE: each filter kind, composition, empty spec = no filter.
  - `column_range`, `summary_stats`, `get_table_page` on a synthetic project.
  - discovery: timestamped CSV, `cp_features` exclusion, nested LUT, scoped predictions
    (added on this branch — keep/extend).
  - app pure helpers: `build_chart_spec` (multi-Y), `query_for_spec` dispatch incl. filters,
    `make_color_map`, slider-bounds builder, KPI formatter, ag-grid column spec builder.
- `ruff check bfs2/ tests/` and `mypy bfs2/` clean (format only changed files).

### 8.2 Runtime (the part static tests can't cover — run on Windows with deps installed)
1. `uv pip install -e ".[analytics]"` pulls DMC/iconify/ag-grid.
2. `python -m bfs2.ui.dashboard.launch --project-root F:\Lattice_20260220_AICS61_H2B
   --source-type tif --session-id test` opens the pywebview window.
3. Verify against the real dataset (S0, 2102 tracks, predicted_class present):
   - Dark theme everywhere, no white flashes, sidebar collapses with the Burger.
   - Scene + track selectors searchable; chart renders < 1 s after the one-time load.
   - Cycle every chart type (scatter, line, line+markers, trellis, histogram, box, violin,
     bar, stacked-area) — each renders themed.
   - Numeric RangeSlider (e.g. `gpu_volume_um3...`) narrows chart + table + KPIs together.
   - Class MultiSelect and timepoint RangeSlider filter live; Reset clears them.
   - KPI cards update with filters; ag-grid sorts/paginates/exports CSV.
   - Multi-Y compare (≥2 features) overlays correctly.
   - Box/lasso select on scatter/line → napari filters to those tracks.
   - Export HTML (standalone) and Export MP4 (one selected track) still work.
4. `streamlit run BFS.py` → Visualize → Napari Viewer → Data Viewer: Open/Update/Stop;
   no crash when `analytics` extra absent (graceful install message).

## 9. Implementation phases (dynamic workflow, ultracode)
1. **Backend** — `FilterSpec`, `_where`, filtered query methods, `column_range`,
   `summary_stats`, `get_table_page` + tests. (track_data.py)
2. **Plotting** — multi-Y + dual-axis in build_figure + tests. (track_plots.py)
3. **Deps** — analytics extra + requirements-ci.
4. **App rewrite** — DMC AppShell, all controls/filters/stats/table, callbacks wired to
   FilterSpec, ids preserved. (dashboard/app.py) + helper unit tests.
5. **Validate** — pytest unit + ruff + mypy + import smoke; adversarial review of
   security (column validation), id preservation, lazy imports, back-compat.

## 10. Risks / guardrails
- **SQL injection**: user values are always parameters; only validated column names are
  interpolated. Reuse `_validate_column_names`.
- **DMC API drift**: target DMC 1.x (Mantine 7) syntax only (AppShell sub-components,
  `forceColorScheme`). Do not use 0.12 syntax.
- **Lazy imports**: DMC/iconify/ag-grid imported only inside the subprocess builder.
- **Perf**: one-time table materialization already done; filters run as fast WHEREs.
- **CI**: DMC/dash not installed in CI → keep app-layer tests to pure helpers; mark any
  server/render test `gui`/`integration` and skip in CI.
- **Don't break** the existing Streamlit "Launch Napari" path or the IPC contract.
```
