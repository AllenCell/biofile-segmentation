"""
Plotly Dash layout + callbacks for the interactive Data Viewer.

Runs inside the Data Viewer subprocess (see ``launch.py``). The UI exposes a
chart-type registry over the merged track table: pick a chart type, X/Y/color/
facet columns and a scene, optionally narrow to specific tracks, and the figure
updates. Selecting points (click/box/lasso) writes a ``filter_tracks`` IPC
command so the paired napari window highlights those tracks.

Callbacks delegate to the pure helpers :func:`build_chart_spec` and
:func:`query_for_spec` (and :func:`bfs2.analytics.track_plots.build_figure`) so
the data logic is unit-testable without a running server.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from bfs2.analytics.track_plots import (
    CHART_TYPES,
    ChartSpec,
    build_figure,
    selection_to_track_ids,
)

__all__ = [
    "DashboardConfig",
    "build_chart_spec",
    "build_dash_app",
    "make_color_map",
    "query_for_spec",
]

# Default cap on tracks shown when no explicit selection is made.
DEFAULT_MAX_TRACKS = 50

# Plotly's default qualitative palette (Plotly category10-ish), inlined to avoid
# importing plotly.express just for the color list.
_PALETTE = (
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
    "#FF97FF",
    "#FECB52",
)


@dataclass
class DashboardConfig:
    """Runtime context the dashboard needs to talk to napari over IPC."""

    project_root: str = ""
    session_id: str = ""
    source_type: str = "tif"
    image_dirs: list[str] = field(default_factory=list)
    mask_dirs: list[str] = field(default_factory=list)


def make_color_map(categories: list[str]) -> dict[str, str]:
    """Return a stable category->color mapping (consistent across reruns)."""
    palette = itertools.cycle(_PALETTE)
    return {cat: next(palette) for cat in categories}


def _normalize_dropdown(value: str | None) -> str | None:
    return None if value in (None, "", "(none)") else value


def build_chart_spec(
    chart_type: str,
    x: str,
    y: str,
    color_by: str | None,
    facet_by: str | None,
    color_map: dict[str, str] | None = None,
) -> ChartSpec:
    """Assemble a :class:`ChartSpec` from raw dropdown values (pure)."""
    return ChartSpec(
        chart_type=chart_type,
        x=x or "timepoint",
        y=y,
        color_by=_normalize_dropdown(color_by),
        facet_by=_normalize_dropdown(facet_by),
        color_map=color_map or {},
    )


def query_for_spec(store, spec: ChartSpec, scene: str | None, track_ids: list[int] | None):
    """Pull the right DataFrame for ``spec`` from the store (pure dispatch)."""
    ct = spec.chart_type
    if ct == "stacked_area":
        return store.get_class_proportions(class_col=spec.color_by or "predicted_class", x=spec.x, scene=scene)
    if ct in ("histogram", "box", "violin"):
        return store.get_feature_distribution(spec.y, scene=scene, track_ids=track_ids or None)
    # Timeseries-like charts (scatter/line/line+markers/trellis/bar).
    ids = track_ids or store.track_ids(scene)[:DEFAULT_MAX_TRACKS]
    cols = [c for c in (spec.x, spec.y, spec.color_by, spec.facet_by, "object_id") if c]
    return store.get_track_timeseries(ids, cols, scene=scene)


def _dropdown_options(values: list[str], include_none: bool = False) -> list[dict]:
    opts = [{"label": "(none)", "value": "(none)"}] if include_none else []
    opts.extend({"label": str(v), "value": str(v)} for v in values)
    return opts


def build_dash_app(store, cfg: DashboardConfig | None = None):
    """Build the Dash application for ``store``.

    Imports Dash lazily so importing this module does not require Dash.
    """
    from dash import Dash, Input, Output, State, dcc, html

    cfg = cfg or DashboardConfig()

    numeric_cols = store.numeric_feature_columns()
    categorical_cols = store.categorical_columns()
    all_cols = store.all_columns()
    scenes = store.scenes()
    default_color = "predicted_class" if "predicted_class" in categorical_cols else None
    color_map = make_color_map(store.category_values(default_color)) if default_color else {}

    app = Dash(__name__, title="BFS Data Viewer")

    controls = html.Div(
        [
            dcc.Dropdown(
                id="dv-scene",
                options=_dropdown_options(scenes),
                value=scenes[0] if scenes else None,
                clearable=False,
                placeholder="Scene",
            ),
            dcc.Dropdown(
                id="dv-chart-type",
                options=_dropdown_options(list(CHART_TYPES)),
                value="line",
                clearable=False,
            ),
            dcc.Dropdown(id="dv-x", options=_dropdown_options(all_cols), value="timepoint", clearable=False),
            dcc.Dropdown(
                id="dv-y",
                options=_dropdown_options(numeric_cols),
                value=numeric_cols[0] if numeric_cols else None,
                clearable=False,
            ),
            dcc.Dropdown(
                id="dv-color",
                options=_dropdown_options(categorical_cols, include_none=True),
                value=default_color or "(none)",
                clearable=False,
            ),
            dcc.Dropdown(
                id="dv-facet",
                options=_dropdown_options(["track_id", *categorical_cols], include_none=True),
                value="track_id",
                clearable=False,
            ),
            dcc.Dropdown(id="dv-tracks", options=[], value=[], multi=True, placeholder="Tracks (all if empty)"),
            html.Button("Visualize in napari", id="dv-napari-btn", n_clicks=0),
            html.Button("Export HTML", id="dv-export-btn", n_clicks=0),
            html.Button("Export MP4 (selected track)", id="dv-mp4-btn", n_clicks=0),
            dcc.Download(id="dv-download"),
            dcc.Download(id="dv-download-mp4"),
            html.Div(id="dv-mp4-status", style={"fontSize": "12px", "color": "#666"}),
        ],
        style={"display": "flex", "flexDirection": "column", "gap": "8px", "width": "260px"},
    )

    layout = html.Div(
        [
            html.H3("BFS Data Viewer"),
            html.Div(
                [controls, dcc.Graph(id="dv-chart", style={"flex": "1", "height": "80vh"})],
                style={"display": "flex", "gap": "16px"},
            ),
            dcc.Interval(id="dv-heartbeat", interval=1000, n_intervals=0),
        ]
    )
    app.layout = layout
    # Stash pure context for tests/introspection.
    app._bfs_color_map = color_map  # type: ignore[attr-defined]

    @app.callback(Output("dv-tracks", "options"), Input("dv-scene", "value"))
    def _update_track_options(scene):
        return _dropdown_options([str(t) for t in store.track_ids(scene)])

    @app.callback(
        Output("dv-chart", "figure"),
        Input("dv-scene", "value"),
        Input("dv-chart-type", "value"),
        Input("dv-x", "value"),
        Input("dv-y", "value"),
        Input("dv-color", "value"),
        Input("dv-facet", "value"),
        Input("dv-tracks", "value"),
    )
    def _update_chart(scene, chart_type, x, y, color_by, facet_by, tracks):
        spec = build_chart_spec(chart_type, x, y, color_by, facet_by, color_map)
        track_ids = [int(t) for t in (tracks or [])]
        df = query_for_spec(store, spec, scene, track_ids or None)
        return build_figure(df, spec)

    @app.callback(
        Output("dv-napari-btn", "n_clicks"),
        Input("dv-napari-btn", "n_clicks"),
        State("dv-chart", "selectedData"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _send_to_napari(_n, selected, scene):
        track_ids = selection_to_track_ids(selected)
        _push_to_napari(cfg, scene, track_ids)
        return 0

    @app.callback(
        Output("dv-chart", "clickData"),
        Input("dv-chart", "selectedData"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _on_select(selected, scene):
        track_ids = selection_to_track_ids(selected)
        if track_ids:
            _push_to_napari(cfg, scene, track_ids)
        return None

    @app.callback(
        Output("dv-download", "data"),
        Input("dv-export-btn", "n_clicks"),
        State("dv-chart", "figure"),
        prevent_initial_call=True,
    )
    def _export_html(_n, figure):
        import plotly.io as pio

        html_str = pio.to_html(figure, include_plotlyjs="cdn", full_html=True)
        return {"content": html_str, "filename": "bfs_data_viewer.html"}

    @app.callback(
        Output("dv-download-mp4", "data"),
        Output("dv-mp4-status", "children"),
        Input("dv-mp4-btn", "n_clicks"),
        State("dv-scene", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-tracks", "value"),
        prevent_initial_call=True,
    )
    def _export_mp4(_n, scene, feature, color_by, tracks):
        from dash import dcc as _dcc
        from dash import no_update

        track_id = _single_track(tracks)
        if track_id is None:
            return no_update, "Select exactly one track to export an MP4."
        try:
            path = _export_track_movie(store, cfg, scene, track_id, feature, _normalize_dropdown(color_by))
        except Exception as exc:
            return no_update, f"MP4 export failed: {exc}"
        return _dcc.send_file(str(path)), f"Exported {path.name}"

    @app.callback(Output("dv-heartbeat", "n_intervals"), Input("dv-heartbeat", "n_intervals"))
    def _heartbeat(n):
        _emit_heartbeat(cfg)
        return n

    return app


def _single_track(tracks) -> int | None:
    """Return the single selected track id, or None if not exactly one."""
    ids = [int(t) for t in (tracks or [])]
    return ids[0] if len(ids) == 1 else None


def _export_track_movie(store, cfg: DashboardConfig, scene, track_id: int, feature: str, color_by: str | None):
    """Render a per-track MP4 under <project_root>/visualizations/ (side effect)."""
    import re
    from pathlib import Path

    from bfs2.analytics.track_data import scene_to_napari_position
    from bfs2.visualization.track_movie import export_track_movie

    out_dir = Path(cfg.project_root or ".") / "visualizations"
    # Sanitize the feature column before using it in a filename so a column with
    # path separators or traversal tokens can't escape visualizations/.
    safe_feature = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(feature)).strip("._") or "feature"
    output_path = out_dir / f"track_{track_id}_{safe_feature}.mp4"
    raw_dir = cfg.image_dirs[0] if cfg.image_dirs else ""
    mask_dir = cfg.mask_dirs[0] if cfg.mask_dirs else ""
    # Convert the normalized scene key (e.g. "S0") to the napari position id the
    # volume loader expects, mirroring _push_to_napari().
    scene_position = scene_to_napari_position(scene, cfg.source_type) if scene else scene
    return export_track_movie(
        store,
        scene=scene_position,
        track_id=track_id,
        feature=feature,
        raw_dir=raw_dir,
        mask_dir=mask_dir,
        source_type=cfg.source_type,
        color_by=color_by,
        output_path=output_path,
    )


def _push_to_napari(cfg: DashboardConfig, scene: str | None, track_ids: list[int]) -> None:
    """Launch or update the napari window for the selected tracks (side effect)."""
    if not cfg.project_root or not cfg.session_id:
        return
    from bfs2.analytics.track_data import scene_to_napari_position
    from bfs2.visualization import ipc, napari_launch

    position = scene_to_napari_position(scene, cfg.source_type) if scene else None
    if ipc.is_alive(cfg.project_root, cfg.session_id, "napari"):
        ipc.write_napari_command(
            cfg.project_root, cfg.session_id, track_ids=track_ids, position=position, mode="overlay"
        )
    else:
        napari_launch.launch_napari(
            cfg.project_root,
            cfg.image_dirs,
            cfg.mask_dirs,
            cfg.source_type,
            session_id=cfg.session_id,
            scene=position,
            initial_track_filter=track_ids,
        )


def _emit_heartbeat(cfg: DashboardConfig) -> None:
    if not cfg.project_root or not cfg.session_id:
        return
    from bfs2.visualization import ipc

    ipc.write_heartbeat(cfg.project_root, cfg.session_id, "dashboard")
