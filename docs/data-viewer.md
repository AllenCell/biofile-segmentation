# Data Viewer (Interactive Track Analysis)

The **Data Viewer** is a general-purpose, interactive analysis tool for exploring
per-object/per-track results — features, tracking, and classification — and fusing
them with the image data in napari. Cell‑cycle / mitosis classification is its first
use case, but it graphs **any** numeric feature against time and colors by **any**
categorical column, so it works for any pipeline output.

It runs as a **Plotly Dash app in its own native window** (via `pywebview`), launched
as a subprocess from the Streamlit **Visualize** tab. The dashboard and a napari
viewer sit side by side: select tracks in the dashboard and the **same** napari
window filters to them — no relaunch.

---

## Requirements

The Data Viewer is gated behind the `analytics` optional dependency group. The Windows
installer and the `headless` extra already include it; for a manual checkout:

```bash
uv pip install --system -e ".[analytics]"
```

- **DuckDB + PyArrow** — fast, zero-copy reads of the feature/tracking/classification
  tables (parquet, CSV, or a mix).
- **Dash + Plotly** — the interactive charts and the standalone HTML export.
- **Dash Mantine Components, dash-iconify, dash-ag-grid, dash-dynamic-grid-layout** — the
  control rail, icons, data table and the draggable, resizable panel grid.
- **kaleido** — PNG/SVG figure export. Without it, HTML export still works and PNG/SVG
  report why they could not run.
- **pywebview** — renders the dashboard in a native desktop window. On Linux it needs a
  webview backend (GTK or Qt WebEngine); on Windows it uses the built‑in WebView2. If
  `pywebview` is unavailable the dashboard still serves over `http://127.0.0.1:<port>`
  and you can open it in a browser.

The exports also use `imageio` + `imageio-ffmpeg` (already core deps) for MP4 and
`matplotlib` for the synced plot frames.

---

## Opening the Data Viewer

1. Launch the GUI (the **BFS2** Start Menu shortcut, `bfs2-ui`, or `streamlit run BFS.py`;
   see [Quick Start](quickstart.md#1-launch-the-gui)).
2. Go to **Visualize → Napari Viewer**.
3. Select your **image** and **mask** sources in the existing multiselectors. These
   accept legacy per‑timepoint **TIF** folders *and* **OME‑Zarr** pyramids — the
   viewer is source‑agnostic and zarr loads faster. The Data Viewer needs only a
   features table, so it stays available when no mask source is selected.
4. Check **“Data Viewer (interactive analysis window)”**. The launcher panel appears; it
   says whether the window is running (and on which port).
5. Click **Open Data Viewer**. A native window opens with the dashboard.
6. Re‑pick sources/scene and click **Update Data Viewer** to refresh the existing window;
   **Stop** closes it. The window is **persistent** for the session and heartbeat‑guarded
   (if you close it, the next Open relaunches it).

If **Enable Annotation Mode** is on in the Visualize tab, the napari window the Data
Viewer opens starts with the annotation interface, the custom classes, and the
annotation file picked under *Load from Annotation File* (or a new file), so
mis‑classified cells can be corrected from the dashboard.

The results tables (`features/`, `tracked/`, `classification/`) are read from the
project root for **both** TIF and zarr projects — postprocessing does not copy them
into `ZarrOut/`, so the same data layer serves both.

---

## Using the dashboard

The dashboard has a header with a theme toggle, a collapsible control rail on the left,
and a main area of panels: KPI cards, the main chart, a lineage tree and a paginated data
table. Panels can be dragged and resized (**Add panel**, **Even split**, **Restore
layout**). Chart, KPIs and table update together.

| Rail section | Controls |
|---|---|
| **Data** | **Scene**, **Max tracks to plot**, **Tracks** (narrow to specific track IDs, or leave empty for all) |
| **Classifier** | **Prediction run** (which predictions file to use), **Compare classifiers** (add runs to compare) |
| **Chart** | **Type** (`scatter`, `line`, `line+markers`, `trellis` — small multiples, one panel per track — `scatter3d`, `histogram`, `box`, `violin`, `bar`, `stacked_area`), **X axis** (default `timepoint`), **Y (features)** (one or more numeric features), **Color by** (any categorical column, e.g. `predicted_class`; colors are stable across reruns and exports), **Facet by** (for `trellis`, default `track_id`), **Marker size**, **Trellis columns**, **Timelapse interval (min/frame)** and **X units**, and *Grey context dots* |
| **Filters** | Spatial zone (**Select zone**), **Class**, **Confidence**, **Timepoint**, numeric filters on any feature (**Add numeric filter**), a category filter column; **Quality control**: **Outlier rule (× median volume)** and **Outlier direction** (shown when a volume column exists), **Min track length**, **QC mode** (*Exclude* or *Show only*), **Export outliers (CSV)**, **Reset filters** |
| **Actions** | **Visualize in napari**, figure export (**HTML**, **PNG**, **SVG**), **Export MP4 (selected track)** with its **FPS** |

**Presets.** Above the panels, **Save preset** / **Load preset** / **Delete** store named
views (panels, layout, axes, color, binning and filters) in
`<project>/.data_viewer/presets.json`; **Set as default** loads the current view on the
next launch; **Export to file** / **Import from file** share a view as a `.json` file.

**Selecting tracks → napari.** On the *selectable* chart types (`scatter`, `line`,
`line+markers`, `trellis`) every point carries its `track_id` as `customdata`.
Click / box / lasso‑select points, then press **Visualize in napari**: the selected
track IDs are written to the IPC command channel and the napari viewer filters to
exactly those tracks. Select a different set and it re‑filters the same window.

---

## Exports

Figure, MP4 and outlier exports are written under `<project>/visualizations/exports/` and
also downloaded by the browser; the status line names the written file.

- **HTML / PNG / SVG** — the current figure, as a standalone, fully interactive Plotly
  HTML file (Plotly JS via CDN), or as a static image (PNG/SVG need `kaleido`).
- **Per‑track MP4** — for a single selected track, renders a cropped orthogonal
  (xy / xz / yz) max‑projection movie that **follows the track over time** with its
  mask contour drawn, beside a **synced feature‑vs‑time plot with a moving playhead**.
  It runs in the background; **FPS** sets the playback rate (default 7, 1–60). Frames are
  written via `imageio-ffmpeg`; output is capped at `MAX_EXPORT_FRAMES` (600) frames.
- **Outliers (CSV)** — two timestamped files: the short tracks
  (`qc_short_tracks_<timestamp>.csv`) and the track/timepoint rows the outlier rule flags
  (`qc_outlier_rows_<timestamp>.csv`).
- **Data table** — **Export CSV** on a table panel downloads that table's rows through the
  browser.

---

## How it works (architecture)

```
Streamlit (Visualize tab)                 Data Viewer subprocess (native window)
  data_viewer_panel.render_*  ── Popen ─▶  bfs2.ui.dashboard.launch.main
      │  writes dashboard cmd                 │  Dash app (build_dash_app)
      ▼                                       │  TrackDataStore (DuckDB merge)
  .napari_ipc/<session>/  ◀── heartbeats ──┐  │
      ▲  napari_command.json               │  ▼  click/lasso → write_napari_command
      │                                    └─ napari (launch_napari + QTimer poll)
   napari window  ◀── filter_tracks ───────────┘  apply_track_filter(...)
```

- **One DuckDB view** merges `features` ⨝ `object_id_to_track_id.csv` ⨝
  `*_predictions.csv` on `(scene, object_id, timepoint)`. Scene names are normalized
  so zarr `Position_S0` joins table `S0`.
- **File‑based IPC** in `.napari_ipc/<session_id>/` carries `filter_tracks` commands
  (dashboard → napari) and heartbeats both ways; commands are atomic, `seq`‑gated, and
  applied by a Qt `QTimer` inside the napari process.
- **Persistence/liveness** is tracked by heartbeat freshness (not process handles), so
  it survives Streamlit reruns and only relaunches a window when it is actually dead.

---

## API reference

All data/figure/IPC logic lives in importable modules (the Dash/Streamlit layers are
thin), so it can be reused and is unit‑tested without a running server.

### `bfs2.analytics.track_data` — DuckDB merge + queries

| Symbol | Description |
|---|---|
| `discover_sources(project_root) -> DataSources` | Locate the features table (`features.parquet/` or `features.csv`), tracking LUTs (`tracked/*/object_id_to_track_id.csv`), and predictions (`classification/all_predictions.csv` or `*_predictions.csv`). Captures an mtime signature for cache invalidation. |
| `DataSources` (frozen dataclass) | `features_glob`, `features_is_parquet`, `lut_globs`, `tracking_stats_globs`, `predictions_globs`, `predictions_name`, `extra_predictions`, `mtime_signature`, `project_root`; `.has_features`. |
| `TrackDataStore(sources)` | Opens a DuckDB connection and builds the merged `VIEW`. |
| `TrackDataStore.numeric_feature_columns()` | Numeric columns eligible for the Y axis (ids/keys excluded). |
| `TrackDataStore.categorical_columns()` | Low‑cardinality string columns + `predicted_class` for color‑by. |
| `TrackDataStore.all_columns()` | All merged column names. |
| `TrackDataStore.scenes()` | Distinct scene keys. |
| `TrackDataStore.track_ids(scene=None)` | Track IDs (optionally for one scene). |
| `TrackDataStore.category_values(column)` | Distinct values of a categorical column (for a stable color map). |
| `TrackDataStore.get_track_timeseries(track_ids, columns, scene=None)` | Tidy per‑timepoint rows for the given tracks/columns (filtered in SQL — never a full‑table load). |
| `TrackDataStore.get_feature_distribution(feature, scene=None, track_ids=None)` | Values for histogram/box/violin. |
| `TrackDataStore.get_class_proportions(class_col="predicted_class", x="timepoint", scene=None)` | Per‑X class fractions for `stacked_area`. |
| `TrackDataStore.get_track_centroids(track_id, scene=None)` | Per‑timepoint `(object_id, centroid)` used to crop the MP4. |
| `TrackDataStore.is_stale()` / `.close()` | Stale‑against‑disk check / release the connection. |
| `norm_scene_value(value)` / `scene_to_napari_position(scene_key, source_type)` | Normalize a scene id (`Position_S0`↔`S0`) / map a scene back to what the napari loaders expect. |

### `bfs2.analytics.track_plots` — pure Plotly builders

| Symbol | Description |
|---|---|
| `CHART_TYPES` | The supported chart‑type strings (see *Using the dashboard*). |
| `ChartSpec` (dataclass) | Declarative chart description: `chart_type`, `x`, `y` (plus `y_extra` and `dual_axis` for several Y features), `color_by`, `facet_by`, `track_col`, `nbins`, `barmode`, `max_facets`, `trellis_cols`, `marker_size`, `color_map`, time-axis fields (`x_time_interval_min`, `x_time_unit`, `x_label`) and binning/context fields. |
| `build_figure(df, spec) -> go.Figure` | Dispatch on `spec.chart_type` and build the figure; selectable types carry `track_id` as `customdata`. |
| `figure_to_html(fig) -> str` | Serialize a figure to a standalone interactive HTML string. |
| `selection_to_track_ids(selected_data) -> list[int]` | Map a Plotly/Dash selection payload (`points[].customdata`) to track IDs. |

### `bfs2.visualization.ipc` — dashboard ↔ napari channel

| Symbol | Description |
|---|---|
| `ipc_dir(project_root, session_id) -> Path` | The per‑session IPC directory. |
| `write_napari_command(...) -> int` | Write a `filter_tracks` command (atomic, monotonic `seq`); returns the seq. |
| `write_dashboard_command(...) -> int` | Streamlit → dashboard command (set sources / reload). |
| `read_command(project_root, session_id, which)` | Read the latest command for `"napari"` or `"dashboard"`. |
| `write_heartbeat(...)` / `read_heartbeat(...)` | Liveness beacons (include pid/port). |
| `is_alive(project_root, session_id, which, stale_secs=6.0) -> bool` | Heartbeat‑freshness liveness check (cross‑platform). |
| `dashboard_port(project_root, session_id) -> int \| None` | Port the running dashboard advertised. |
| `should_apply(command, last_seq) -> bool` | Seq gate used by the napari poll loop. |
| `napari_poll_source(ipc_dir_path, ...) -> str` | Returns the Python block injected into the napari launcher that polls the command file on a `QTimer`. |

### `bfs2.visualization.napari_launch` — reusable launcher

| Symbol | Description |
|---|---|
| `build_napari_script(...) -> str` | Generate the napari launcher script (image/mask dirs, source type, display options, optional IPC poll block). |
| `launch_napari(project_root, image_dirs, mask_dirs, source_type, *, session_id=None, initial_track_filter=None, ...) -> Popen` | Spawn napari; when `session_id` is set it polls the IPC channel and filters live. Used by both the Streamlit “Launch Napari” button and the dashboard. |

### `bfs2.visualization.widgets`

| Symbol | Description |
|---|---|
| `apply_track_filter(state, track_ids, mode="overlay") -> int` | Filter the open napari Tracks layer to a **set** of track IDs (single‑track filtering is the one‑element case). Works identically for TIF and zarr. |

### `bfs2.visualization.track_movie` — per‑track MP4

| Symbol | Description |
|---|---|
| `render_track_frame(img_zyx, lbl_zyx, object_id, thumb=128, contour_rgb=(255,255,0))` | One timepoint’s xy/xz/yz projection strip with the object’s mask contour. |
| `render_feature_plot_frame(times, values, current_t, ...)` | Feature‑vs‑time plot (Agg) with a playhead at `current_t`. |
| `composite_frame(image_panel, plot_panel)` | Stack image + plot panels side by side at matched height. |
| `export_track_movie(store, scene, track_id, feature, raw_dir, mask_dir, source_type="tif", color_by=None, voxel_size=..., output_path=..., fps=7, ...) -> Path` | Orchestrator: pull the track time series, load volumes via the source‑agnostic loader, render+composite each frame, write the MP4. `writer`/`provider` are injectable for testing. |

### `bfs2.ui.dashboard.app` — Dash layout + callbacks

| Symbol | Description |
|---|---|
| `DashboardConfig` (dataclass) | `project_root`, `session_id`, `source_type`, `image_dirs`, `mask_dirs`. |
| `build_dash_app(store, cfg=None) -> dash.Dash` | Build the app (layout + callbacks). |
| `build_chart_spec(...) -> ChartSpec` | Pure: assemble a `ChartSpec` from the UI control values. |
| `query_for_spec(store, spec, scene, track_ids)` | Pure: pick the right `TrackDataStore` query for a spec. |
| `make_color_map(categories) -> dict` | Stable category→color map. |
| `selection_to_track_ids(...)` | Re‑exported selection mapper used by the select callback. |

### `bfs2.ui.dashboard.launch` — subprocess entry point

| Symbol | Description |
|---|---|
| `parse_args(argv=None)` | CLI: `--project-root --image-dirs --mask-dirs --source-type {tif,zarr} --session-id --host --port`, the annotation options (`--annotation-mode --annotation-classes --annotation-save-name --annotation-add-timestamp --annotation-file`) and `--debug`. |
| `build_config(args) -> DashboardConfig` | Pure args→config. |
| `find_free_port(host="127.0.0.1") -> int` | Pick an open port for the Dash server. |
| `main(argv=None) -> int` | Build the store, start the Dash server thread + heartbeat/command loop, and open the pywebview window. |

Launch it directly (e.g. for debugging) with:

```bash
python -m bfs2.ui.dashboard.launch \
    --project-root /path/to/project \
    --image-dirs /path/to/images --mask-dirs /path/to/masks \
    --source-type tif --session-id dev
```

### `bfs2.ui.streamlit_app.pages.data_viewer_panel` — Streamlit launcher

| Symbol | Description |
|---|---|
| `build_dashboard_launch_args(project_root, image_dirs, mask_dirs, source_type, session_id) -> list[str]` | Pure: build the `python -m bfs2.ui.dashboard.launch ...` argument list. |
| `render_data_viewer_launcher(image_dirs, mask_dirs, source_type, project_root, params, session_id)` | The launcher panel: status (alive/port), **Open Data Viewer / Update Data Viewer / Stop**. |

---

## Troubleshooting

- **“No features table found”** (in the launcher panel) — `discover_sources` found no
  feature table. Run the Features (and Tracking/Classification) stages so `features/`,
  `tracked/`, and `classification/` exist under the project root.
- **No `predicted_class` in color‑by** — the `classification/` predictions are missing;
  the merge keeps feature rows but the column is absent/`NULL`. Run classification, or
  color by another categorical column.
- **Dashboard window doesn’t appear** — `pywebview` has no backend on this machine.
  Open the advertised `http://127.0.0.1:<port>` in a browser, or install a webview
  backend (GTK/Qt on Linux).
- **napari didn’t filter** — confirm the napari window opened from the dashboard
  (it owns that process) and that `.napari_ipc/<session>/` is writable.
