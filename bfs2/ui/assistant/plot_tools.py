"""Tools that draw a chart or a fit and return it as an image Claude sees and the user sees under the reply.

A mixin of ``AssistantTools`` (see ``tool_base``; figures go back through ``ToolMixin.figure_reply``).

- ``bfs_plot`` reads the rows a chart needs from the project's explore view
  (:mod:`bfs2.analytics.explore.views`) with the structured query's ``where`` conditions (values
  bound, never pasted into SQL), builds the figure with the Data Viewer's own builders
  (:func:`bfs2.analytics.track_plots.build_figure`) and renders it with
  :func:`bfs2.analytics.explore.render.render_figure`. Above :data:`MAX_POINTS` values a
  histogram, box or violin of one project is aggregated in DuckDB by
  :mod:`bfs2.analytics.dist_agg` and drawn from every value; any other chart is sampled with a
  fixed seed (whole tracks for line and trellis charts) and the result says so.
- ``bfs_fit_curve`` takes the median of y per replicate (the well when wells are annotated, else
  the scene) at each x level, parses a dose column with :mod:`bfs2.analytics.dose_response`, fits
  one :mod:`bfs2.analytics.curve_fits` model per group and returns the parameter table with the
  fit drawn over the points.

Both return the numbers as text first. When no image backend works (no kaleido or Chrome, and no
matplotlib) the image is left out and the text says why, so Claude still has the numbers.
The analytics modules are imported when a tool runs: they pull in DuckDB, plotly and scipy, which
``tools.py`` does not need at import.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

from mcp.types import CallToolResult
from pydantic import BaseModel, ConfigDict

from .tool_base import ToolMixin, content_result, structured_content_errors

if TYPE_CHECKING:
    import pandas as pd

    from bfs2.analytics.curve_fits import CurveFit
    from bfs2.analytics.explore.render import RenderedFigure
    from bfs2.analytics.explore.structured_query import Condition as QueryCondition
    from bfs2.analytics.explore.views import ProjectView, ViewCache
    from bfs2.analytics.track_plots import ChartSpec

#: Values drawn per chart; more are aggregated (distributions of one project) or sampled with SAMPLE_SEED.
MAX_POINTS = 50_000
SAMPLE_SEED = 0
#: Groups bfs_fit_curve fits in one call.
MAX_FIT_GROUPS = 24
#: An x with more distinct values is a covariate: per replicate it is summarized by its median
#: instead of grouping by it (a dose series or time course has far fewer levels).
MAX_X_LEVELS = 100
#: Dose levels below which a dose-response fit gets a warning, whatever the model's own minimum.
MIN_DOSE_LEVELS = 5
#: A colour column with more values is continuous: points are not coloured by it.
MAX_COLOR_GROUPS = 40

PlotChart = Literal["scatter", "line", "histogram", "box", "violin", "bar", "stacked_area", "scatter3d", "trellis"]
#: :data:`bfs2.analytics.curve_fits.MODELS` without the LOWESS smoother, which has no parameters to report.
FitModel = Literal[
    "constant",
    "linear",
    "poly2",
    "poly3",
    "power",
    "log_linear",
    "exponential",
    "exp_plateau",
    "michaelis_menten",
    "hill4",
    "hill3",
    "hill5",
    "boltzmann",
    "logistic_growth",
    "gompertz",
]
Per = Literal["object", "replicate"]
#: :data:`bfs2.analytics.explore.structured_query.OPERATORS`.
Op = Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "between", "is_null", "not_null"]

PROJECT = "project"
_CATEGORY_X_CHARTS = frozenset({"box", "violin", "bar", "stacked_area"})
_TIME_X_CHARTS = frozenset({"line", "trellis", "stacked_area"})
_PATH_CHARTS = frozenset({"line", "trellis"})
_DIST_CHARTS = frozenset({"histogram", "box", "violin"})
#: Columns every merged table has, together unique per object: the seeded sample hashes them.
_SAMPLE_KEYS = ("scene_key", "timepoint", "object_id")
_SCENE_KEY = re.compile(r"S\d+")
_CENTROID_X = re.compile(r"(?:^|_)centroid_x(?:_|$)")
_TAG = re.compile(r"<[^>]+>")

_VIEW_CACHE: ViewCache | None = None
_VIEW_CACHE_LOCK = threading.Lock()


class Condition(BaseModel):
    """One filter: column op value. The value is bound, never pasted into SQL."""

    model_config = ConfigDict(extra="forbid")
    column: str
    op: Op
    value: float | str | list[float | str] | None = None


# --------------------------------------------------------------------------- data access


def _view_cache() -> ViewCache:
    """The open project views the plot tools share (one per project folder, LRU)."""
    global _VIEW_CACHE
    from bfs2.analytics.explore.views import ViewCache

    with _VIEW_CACHE_LOCK:
        if _VIEW_CACHE is None:
            _VIEW_CACHE = ViewCache()
        return _VIEW_CACHE


def _conditions(where: Sequence[Condition | Mapping[str, Any]] | None, scene: str | None) -> tuple[QueryCondition, ...]:
    """Structured-query conditions from the tool's ``where`` (models or plain dicts) and ``scene``."""
    from bfs2.analytics.explore.structured_query import conditions_from_dicts

    items = [w.model_dump() if isinstance(w, BaseModel) else dict(w) for w in where or ()]
    if scene:
        column = "scene_key" if _SCENE_KEY.fullmatch(scene.strip()) else "scene_id"
        items.append({"column": column, "op": "==", "value": scene.strip()})
    return conditions_from_dicts(items)


@dataclass(frozen=True)
class _Column:
    """One column as every project names it, and the name results show (the image-chain suffix removed)."""

    display: str
    per_view: tuple[str, ...]
    numeric: bool


def _display(view: ProjectView, column: str) -> str:
    from bfs2.analytics.explore.views import common_suffix

    suffix = common_suffix(view.columns)
    return column[: -len(suffix)] if suffix and column.endswith(suffix) and column != suffix else column


def _column(views: Sequence[ProjectView], name: str) -> _Column:
    """``name`` resolved in every view (exact name or a unique stem); ``project`` is the project label.

    Raises:
        ExploreError: an unknown or ambiguous name, or projects that name it differently.
    """
    from bfs2.analytics.explore.views import ExploreError, resolve_column

    if name == PROJECT and all(PROJECT not in v.columns for v in views):
        return _Column(PROJECT, (PROJECT,) * len(views), False)
    resolved = tuple(resolve_column(name, list(v.columns)) for v in views)
    shown = {_display(v, c) for v, c in zip(views, resolved, strict=True)}
    if len(shown) > 1:
        raise ExploreError(
            f"{name!r} resolves to differently named columns across projects ({', '.join(sorted(shown))}); "
            "pass a name all of them share."
        )
    numeric = all(v.is_numeric(c) for v, c in zip(views, resolved, strict=True))
    return _Column(shown.pop(), resolved, numeric)


def _expr(view: ProjectView, column: str, *, as_double: bool = False) -> tuple[str, list[Any]]:
    """SQL and bound params for one resolved column (the ``project`` pseudo-column is the view's label)."""
    from bfs2.analytics.explore.views import quote_ident

    if column == PROJECT and PROJECT not in view.columns:
        return "CAST(? AS VARCHAR)", [view.label]
    ref = quote_ident(column)
    return (f"CAST({ref} AS DOUBLE)" if as_double else ref), []


def _select(view: ProjectView, columns: Sequence[str], numeric: frozenset[str]) -> tuple[str, list[Any]]:
    parts: list[str] = []
    params: list[Any] = []
    for col in columns:
        sql, p = _expr(view, col, as_double=col in numeric)
        parts.append(sql)
        params += p
    return ", ".join(parts), params


def _present(columns: Sequence[str]) -> str:
    from bfs2.analytics.explore.views import quote_ident

    return " AND ".join(f"{quote_ident(c)} IS NOT NULL" for c in columns if c != PROJECT) or "TRUE"


@dataclass(frozen=True)
class _Rows:
    rows: list[tuple[Any, ...]]
    matched: int
    with_values: int
    sampled: str | None = None


def _object_rows(
    view: ProjectView,
    columns: Sequence[str],
    numeric: frozenset[str],
    conditions: Sequence[QueryCondition],
    required: Sequence[str],
    *,
    whole_tracks: bool = False,
) -> _Rows:
    """One row per object that matches ``conditions`` and has every ``required`` value.

    Above :data:`MAX_POINTS` such objects a deterministic hash sample (:data:`SAMPLE_SEED`) is
    kept: whole (scene, track) pairs when ``whole_tracks`` and the view is tracked, else objects.
    """
    from bfs2.analytics.explore.structured_query import build_where
    from bfs2.analytics.explore.views import MERGED, quote_ident

    limit, seed = MAX_POINTS, SAMPLE_SEED
    where, wparams, _ = build_where(view, conditions)
    present = _present(required)
    matched, with_values = view.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {present}) FROM {MERGED} WHERE {where}", wparams
    )[0]
    select, sparams = _select(view, columns, numeric)
    base = f"FROM {MERGED} WHERE ({where}) AND {present}"
    if with_values <= limit:
        return _Rows(view.execute(f"SELECT {select} {base}", [*sparams, *wparams]), matched, with_values)
    tracked = whole_tracks and {"scene_key", "track_id"} <= set(view.columns)
    n_tracks = 0
    if tracked:
        n_tracks = view.execute(
            f"SELECT COUNT(*) FROM (SELECT DISTINCT scene_key, track_id {base} AND track_id IS NOT NULL)", wparams
        )[0][0]
    if n_tracks:
        keep = max(1, n_tracks * limit // with_values)
        rows = view.execute(
            f"WITH f AS (SELECT * {base}), k AS (SELECT * FROM (SELECT DISTINCT scene_key, track_id FROM f "
            "WHERE track_id IS NOT NULL) ORDER BY hash(scene_key, track_id, ?) LIMIT ?) "
            f"SELECT {select} FROM f SEMI JOIN k USING (scene_key, track_id)",
            [*wparams, seed, keep, *sparams],
        )
        how = f"{keep} of {n_tracks} tracks (whole tracks, seed {seed})"
        return _Rows(rows, matched, with_values, how)
    # Hash only the sample keys the view has (it may lack timepoint); the plotted values break the
    # ties a partial key leaves, so the sample never depends on the order rows are scanned in.
    keys = [k for k in _SAMPLE_KEYS if k in view.columns]
    hashed = [cols for cols in (keys, [c for c in columns if c in view.columns]) if cols]
    order = ", ".join(f"hash({', '.join(quote_ident(c) for c in cols)}, ?)" for cols in hashed)
    rows = view.execute(
        f"SELECT {select} {base} ORDER BY {order} LIMIT ?", [*sparams, *wparams, *[seed] * len(hashed), limit]
    )
    return _Rows(rows, matched, with_values, f"{len(rows)} of {with_values} objects (seed {seed})")


def _replicate_rows(
    view: ProjectView,
    replicate: str,
    keys: Sequence[str],
    values: Sequence[str],
    conditions: Sequence[QueryCondition],
    required: Sequence[str],
    carried: Sequence[str] = (),
) -> _Rows:
    """One row per replicate and key combination: ``replicate``, ``keys``, the median of each of
    ``values``, any value of each ``carried`` column, then the object count.

    A well is one replicate per plate (well names repeat across plates): with a plate column, a
    well's replicate is ``<plate>:<well>``. An object with no ``replicate`` value (no well) is no
    replicate, so it is left out like an object missing a ``required`` value.
    """
    from bfs2.analytics.explore.describe import plate_column, well_column
    from bfs2.analytics.explore.structured_query import build_where
    from bfs2.analytics.explore.views import MERGED, quote_ident

    where, wparams, _ = build_where(view, conditions)
    present = _present([*required, replicate])
    matched, with_values = view.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {present}) FROM {MERGED} WHERE {where}", wparams
    )[0]
    plate = plate_column(view.columns) if replicate == well_column(view) else None
    key_sql, key_params = _select(view, [*([plate] if plate else []), replicate, *keys], frozenset())
    parts = [key_sql]
    parts += [f"MEDIAN(CAST({quote_ident(v)} AS DOUBLE))" for v in values]
    parts += [f"ANY_VALUE({quote_ident(c)})" for c in carried]
    parts.append("COUNT(*)")
    rows = view.execute(
        f"SELECT {', '.join(parts)} FROM {MERGED} WHERE ({where}) AND {present} GROUP BY ALL",
        [*key_params, *wparams],
    )
    if plate:
        rows = [(rep if pl is None else f"{pl}:{rep}", *rest) for pl, rep, *rest in rows]
    return _Rows(rows, matched, with_values)


class _ViewConnection:
    """What :mod:`bfs2.analytics.dist_agg` calls on a DuckDB connection, run through the view's lock and timeout."""

    def __init__(self, view: ProjectView) -> None:
        self._view = view

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> _Fetched:
        return _Fetched(self._view.execute(sql, params or ()))


class _Fetched:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


# --------------------------------------------------------------------------- results


def _rounded(value: Any) -> Any:
    """``value`` with every float at 4 significant digits (the form Claude quotes); NaN becomes None."""
    from bfs2.analytics.explore.views import round_sig

    if isinstance(value, Mapping):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, str | bytes):  # numpy scalar
        value = value.item()
    return round_sig(value)


def _figure_messages(fig: Any) -> list[str]:
    """The notes and empty-chart message the builders wrote into the figure, as plain text.

    Other annotations (facet titles, fit statistics) are not messages.
    """
    empty = len(fig.data) == 0
    out = []
    for ann in fig.layout.annotations:
        if ann.text and (empty or getattr(ann, "name", None) == "dv-note"):
            out.append(" ".join(_TAG.sub(" ", str(ann.text).replace("<br>", " ")).split()))
    return out


def _render(fig: Any, width: int, height: int) -> RenderedFigure:
    from bfs2.analytics.explore.render import render_figure

    return render_figure(fig, width=width, height=height)


def _image_note(rendered: RenderedFigure) -> str | None:
    if rendered.png is None:
        return (
            f"No image could be made on this machine: {rendered.reason} The numbers in this result describe the chart."
        )
    if rendered.backend == "matplotlib":
        return "The image is the simplified matplotlib drawing (no notes or fit annotations in it)."
    return None


def _frame_summary(df: pd.DataFrame, spec: ChartSpec) -> dict[str, Any]:
    """The numbers behind the chart, grouped the way it is drawn and labelled as it labels groups."""
    import pandas as pd

    from bfs2.analytics.explore.render import _label_of, figure_summary
    from bfs2.analytics.track_plots import _label_missing, _normalize_color_by

    color = _normalize_color_by(spec.color_by)
    group = color
    frame = df
    if spec.chart_type in ("box", "violin", "bar") and spec.x in df.columns and spec.x != spec.y:
        group = spec.x
        if color and color != spec.x:
            group = f"{spec.x} | {color}"
            labelled, _ = _label_missing(df, [spec.x, color])
            frame = df.assign(**{group: labelled[spec.x].astype(str) + " | " + labelled[color].astype(str)})
    if group and group in frame.columns:
        frame, _ = _label_missing(frame, [group])
    summary = figure_summary(frame, replace(spec, color_by=group)).to_dict()
    if spec.chart_type == "bar" and summary["value_column"]:
        values = pd.to_numeric(frame[spec.y], errors="coerce")
        if summary["group_column"]:
            means = {_label_of(k): v for k, v in values.groupby(frame[group], dropna=False, sort=False).mean().items()}
        else:
            means = {"all": values.mean()}
        for g in summary["groups"]:
            g["mean"] = float(means.get(g["group"], math.nan))
    return summary


def _aggregate_summary(agg: Any, value: str, group: str | None) -> dict[str, Any]:
    """:func:`_frame_summary`'s numbers for a :mod:`dist_agg` aggregate (exact, over every value)."""
    from bfs2.analytics.explore.render import MAX_SUMMARY_GROUPS
    from bfs2.analytics.track_plots import _missing_label

    groups = [
        {
            "group": (_missing_label(group) if key is None else str(key)) if group else "all",
            "n": g.n_rows,
            "n_missing": g.n_rows - g.n,
            "median": g.median,
            "p25": g.q1,
            "p75": g.q3,
        }
        for key, g in agg.plotted_groups()
    ]
    groups.sort(key=lambda g: (-g["n"], g["group"]))
    return {
        "chart_type": agg.kind,
        "rows": agg.n_rows,
        "value_column": value,
        "group_column": group,
        "groups": groups[:MAX_SUMMARY_GROUPS],
        "groups_total": len(groups),
        "groups_truncated": len(groups) > MAX_SUMMARY_GROUPS,
        "axes": [],
    }


def _fit_entry(fit: CurveFit) -> dict[str, Any]:
    from bfs2.analytics.curve_fits import explain_flags

    entry: dict[str, Any] = {
        "group": fit.group,
        "model": fit.model,
        "ok": fit.ok,
        "n": fit.n,
        "n_distinct_x": fit.n_distinct_x,
    }
    if not fit.ok:
        entry["message"] = fit.message
        return entry
    entry.update(
        params={p: [v, fit.ci_low.get(p), fit.ci_high.get(p)] for p, v in fit.params.items()},
        derived={k: v for k, v in fit.derived.items() if math.isfinite(v)},
        r2=fit.r2,
        aicc=fit.aicc,
        p_vs_constant=fit.p_vs_constant,
        flags=list(fit.flags),
        warnings=explain_flags(fit),
    )
    return entry


# --------------------------------------------------------------------------- the mixin


class PlotTools(ToolMixin):
    """Tools that render charts and curve fits."""

    TOOL_NAMES: ClassVar[tuple[str, ...]] = ("bfs_plot", "bfs_fit_curve")

    def _plot_views(self, projects: Sequence[str] | None) -> list[ProjectView]:
        """The explore view of this project, or of each folder in ``projects`` (relative to this project)."""
        from .data_tools import unique_labels

        roots = [self.project_root] if not projects else [self._project_folder(p) for p in projects]
        # A folder listed twice is one project (as the data tools read it): the cache holds one view per
        # folder, so a second entry would be that same view, drawn twice under the second entry's label.
        unique: dict[str, Path] = {}
        for root in roots:
            unique.setdefault(os.path.normcase(os.path.abspath(root)), root)
        roots = list(unique.values())
        labels = unique_labels([root.name for root in roots])
        return [_view_cache().get(root, label=label) for root, label in zip(roots, labels, strict=True)]

    def _project_folder(self, path: str) -> Path:
        folder = Path(path).expanduser()
        if not folder.is_absolute():
            folder = self.project_root / folder
        if not folder.is_dir():
            raise ValueError(f"Project folder {path!r} does not exist; pass project folders (holding features/).")
        return folder

    @structured_content_errors
    def bfs_plot(
        self,
        chart: PlotChart,
        y: str | None = None,
        x: str | None = None,
        color_by: str | None = None,
        facet_by: str | None = None,
        where: list[Condition] | None = None,
        scene: str | None = None,
        per: Per = "object",
        projects: list[str] | None = None,
        title: str | None = None,
        width: int = 900,
        height: int = 520,
        show_user: bool = True,
    ) -> CallToolResult:
        """Draw a chart with the Data Viewer's own builders and return it as an image you see; with show_user the user sees it under your reply. where filters like bfs_query_features; scene is S3 or a scene name; per='replicate' plots the median per well or scene. line/trellis default x to timepoint; stacked_area stacks color_by (default predicted_class) over x; scatter3d uses centroid x/y/z. Over 50000 values, histogram/box/violin use every value and other charts a fixed-seed sample (the result says). Returns rows_total, rows_plotted, axes and per-group n/median/p25/p75; with no image backend the image is left out and the numbers still come back. Describe only what the image shows. projects: project folders to plot together."""
        from bfs2.analytics.explore.views import ExploreError

        if chart not in get_args(PlotChart):
            raise ExploreError(f"Unknown chart {chart!r}; use one of {', '.join(get_args(PlotChart))}.")
        views = self._plot_views(projects)
        conditions = _conditions(where, scene)
        if chart == "stacked_area":
            built = self._stacked_area(views, x or "timepoint", color_by or "predicted_class", conditions, per)
        elif chart == "scatter3d":
            if per == "replicate":
                raise ExploreError("scatter3d places objects; use per='object'.")
            built = self._scatter3d(views, x, color_by, conditions)
        else:
            built = self._chart(views, chart, y, x, color_by, facet_by, conditions, per)
        fig = built.figure
        if title:
            fig.update_layout(title_text=title)
        rendered = _render(fig, width, height)
        notes = [*built.notes, *_figure_messages(fig)]
        image_note = _image_note(rendered)
        if image_note:
            notes.append(image_note)
        payload: dict[str, Any] = {
            "ok": True,
            "chart": chart,
            "projects": [v.label for v in views],
            "axes": built.axes,
            "per": per,
            "filters": built.filters or "none",
            "rows_total": built.matched,
            "rows_with_values": built.with_values,
            "rows_plotted": built.plotted,
            "sampled": built.sampled,
            "summary": built.summary,
            "render": rendered.to_dict(),
            "notes": list(dict.fromkeys(notes)),
        }
        caption = title or built.caption
        return self.figure_reply(_rounded(payload), rendered.png, caption=caption, show_user=show_user)

    # ---------------------------------------------------------------- chart builders
    def _chart(
        self,
        views: list[ProjectView],
        chart: str,
        y: str | None,
        x: str | None,
        color_by: str | None,
        facet_by: str | None,
        conditions: tuple[QueryCondition, ...],
        per: str,
    ) -> _Built:
        import pandas as pd

        from bfs2.analytics.explore.structured_query import build_where, replicate_column
        from bfs2.analytics.explore.views import ExploreError
        from bfs2.analytics.track_plots import ChartSpec, build_figure

        if not y:
            raise ExploreError(f"A {chart} chart needs y, the feature to plot.")
        y_col = _column(views, y)
        if not y_col.numeric:
            raise ExploreError(f"y must be a numeric column; {y_col.display} is text. Use it as x or color_by.")
        notes: list[str] = []
        if chart == "histogram" and x:
            notes.append("A histogram plots the distribution of y; x was ignored.")
            x = None
        if x is None and chart in _TIME_X_CHARTS:
            x = "timepoint"
        if x is None and chart == "scatter":
            raise ExploreError("A scatter chart needs x as well as y.")
        x_col = _column(views, x) if x else None
        color = _column(views, color_by) if color_by else None
        facet = _column(views, facet_by) if facet_by and chart == "trellis" else None
        if facet_by and chart != "trellis":
            notes.append("facet_by applies to trellis charts only; it was ignored.")
        _, _, words = build_where(views[0], conditions)

        group_x = x_col is not None and (
            chart in _CATEGORY_X_CHARTS or not x_col.numeric or x_col.display == "timepoint"
        )
        if len(views) > 1 and color is None:
            color = _Column(PROJECT, (PROJECT,) * len(views), False)
        frames = []
        matched = with_values = 0
        sampled: list[str] = []
        replicate_name = None
        for i, view in enumerate(views):
            y_name = y_col.per_view[i]
            if per == "replicate":
                rep = replicate_column(view)
                replicate_name = rep
                keys = [c.per_view[i] for c in (x_col if group_x else None, color, facet) if c is not None]
                keys = [k for k in dict.fromkeys(keys) if k != rep]
                values = [y_name] + ([x_col.per_view[i]] if x_col is not None and not group_x else [])
                got = _replicate_rows(view, rep, keys, values, conditions, [y_name])
                names = [rep, *(_display(view, k) for k in keys), *(_display(view, v) for v in values), "n_objects"]
            else:
                cols = [c.per_view[i] for c in (y_col, x_col, color, facet) if c is not None]
                if chart in ("line", "trellis", "scatter") and "track_id" in view.columns:
                    cols.append("track_id")
                cols = list(dict.fromkeys(cols))
                numeric = frozenset({y_name} | ({x_col.per_view[i]} if x_col is not None and x_col.numeric else set()))
                if len(views) == 1 and chart in _DIST_CHARTS:
                    aggregated = self._aggregate(view, chart, y_col, x_col, color, conditions)
                    if aggregated is not None:
                        return aggregated  # more values than MAX_POINTS: drawn from every one of them
                got = _object_rows(view, cols, numeric, conditions, [y_name], whole_tracks=chart in _PATH_CHARTS)
                names = [_display(view, c) for c in cols]
            frame = pd.DataFrame(got.rows, columns=names)
            if len(views) > 1 and PROJECT not in frame.columns:
                frame[PROJECT] = view.label
            frames.append(frame)
            matched += got.matched
            with_values += got.with_values
            if got.sampled:
                sampled.append(f"{view.label}: {got.sampled}" if len(views) > 1 else got.sampled)
        df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        track_col = replicate_name if per == "replicate" and replicate_name else "track_id"
        colour_map = _color_map(df[color.display]) if color is not None else {}
        if color is not None and colour_map is None:
            notes.append(f"color_by {color.display} has more than {MAX_COLOR_GROUPS} values; points are not coloured.")
            if chart not in _DIST_CHARTS | {"bar"}:
                color = None
        spec = ChartSpec(
            chart_type=chart,
            x=x_col.display if x_col is not None else "",
            y=y_col.display,
            color_by=color.display if color is not None else None,
            facet_by=facet.display if facet is not None else None,
            track_col=track_col,
            color_map=colour_map or {},
        )
        fig = build_figure(df, spec)
        if chart == "trellis":
            panels = spec.facet_by or spec.track_col
            n_panels = int(df[panels].nunique()) if panels in df.columns else 0
            if n_panels > spec.max_facets:
                notes.append(f"trellis draws the first {spec.max_facets} of {n_panels} {panels} panels.")
        if sampled:
            notes.append(f"Sampled to stay under {MAX_POINTS} values: " + "; ".join(sampled) + ".")
        if per == "replicate":
            notes.append(f"Each point is the median of the objects of one {replicate_name} (column n_objects).")
        axes = {"x": spec.x or None, "y": spec.y, "color_by": spec.color_by, "facet_by": spec.facet_by}
        return _Built(
            figure=fig,
            axes=axes,
            filters=" and ".join(words),
            matched=matched,
            with_values=with_values,
            plotted=len(df),
            sampled=bool(sampled),
            summary=_frame_summary(df, spec),
            notes=notes,
            caption=_caption(chart, spec.y, spec.x, spec.color_by, views),
        )

    def _aggregate(
        self,
        view: ProjectView,
        chart: str,
        y_col: _Column,
        x_col: _Column | None,
        color: _Column | None,
        conditions: tuple[QueryCondition, ...],
    ) -> _Built | None:
        """A histogram/box/violin of one project drawn from every value (:mod:`dist_agg`) when there
        are more than :data:`MAX_POINTS`; ``None`` to draw it from rows instead."""
        from bfs2.analytics.dist_agg import aggregate_distribution, build_distribution_figure, supports_aggregation
        from bfs2.analytics.explore.structured_query import build_where
        from bfs2.analytics.explore.views import MERGED
        from bfs2.analytics.track_plots import ChartSpec

        y_name = y_col.per_view[0]
        where, params, words = build_where(view, conditions)
        n = view.execute(f"SELECT COUNT(*) FROM {MERGED} WHERE ({where}) AND {_present([y_name])}", params)[0][0]
        if n <= MAX_POINTS:
            return None
        groups = {c.per_view[0] for c in (x_col if chart != "histogram" else None, color) if c is not None}
        if len(groups) > 1 or PROJECT in groups:
            return None
        group = next(iter(groups), None)
        spec = ChartSpec(chart_type=chart, x=y_name, y=y_name, color_by=group)
        if not supports_aggregation(spec):
            return None
        agg = aggregate_distribution(_ViewConnection(view), y_name, chart, color_by=group, where=where, params=params)
        fig = build_distribution_figure(agg, spec)
        y_shown = _display(view, y_name)
        g_shown = _display(view, group) if group else None
        if chart == "histogram":
            fig.update_xaxes(title_text=y_shown)
        else:
            fig.update_yaxes(title_text=y_shown)
            if g_shown:
                fig.update_xaxes(title_text=g_shown)
        fig.update_layout(legend_title_text=g_shown or "")
        matched = view.execute(f"SELECT COUNT(*) FROM {MERGED} WHERE {where}", params)[0][0]
        return _Built(
            figure=fig,
            axes={"x": g_shown if chart != "histogram" else None, "y": y_shown, "color_by": g_shown, "facet_by": None},
            filters=" and ".join(words),
            matched=matched,
            with_values=agg.n_rows,
            plotted=agg.n_rows,
            sampled=False,
            summary=_aggregate_summary(agg, y_shown, g_shown),
            notes=[f"Computed in the database from all {agg.n_rows} values (drawn from summaries, not sampled)."],
            caption=_caption(chart, y_shown, g_shown, None, [view]),
        )

    def _stacked_area(
        self,
        views: list[ProjectView],
        x: str,
        category: str,
        conditions: tuple[QueryCondition, ...],
        per: str,
    ) -> _Built:
        import pandas as pd

        from bfs2.analytics.explore.structured_query import build_where
        from bfs2.analytics.explore.views import MERGED
        from bfs2.analytics.track_plots import ChartSpec, build_figure

        x_col = _column(views, x)
        cat = _column(views, category)
        frames = []
        matched = 0
        _, _, words = build_where(views[0], conditions)
        for i, view in enumerate(views):
            where, wparams, _ = build_where(view, conditions)
            sel, sparams = _select(view, [x_col.per_view[i], cat.per_view[i]], frozenset())
            rows = view.execute(
                f"SELECT {sel}, COUNT(*) FROM {MERGED} WHERE {where} GROUP BY ALL", [*sparams, *wparams]
            )
            frames.append(pd.DataFrame(rows, columns=["x", "category", "count"]))
            matched += sum(int(r[2]) for r in rows)
        df = pd.concat(frames, ignore_index=True)
        df = df.groupby(["x", "category"], dropna=False, as_index=False)["count"].sum()
        df["fraction"] = df["count"] / df.groupby("x", dropna=False)["count"].transform("sum")
        spec = ChartSpec(chart_type="stacked_area", x=x_col.display, y="fraction", color_by=cat.display)
        fig = build_figure(df, spec)
        notes = ["stacked_area counts objects; per='replicate' does not apply to it."] if per == "replicate" else []
        by_category = df.groupby("category", dropna=False)["count"].sum().sort_values(ascending=False)
        summary = {
            "chart_type": "stacked_area",
            "x_levels": int(df["x"].nunique(dropna=False)),
            "objects_per_category": {("(none)" if pd.isna(k) else str(k)): int(v) for k, v in by_category.items()},
        }
        return _Built(
            figure=fig,
            axes={"x": x_col.display, "y": "fraction", "color_by": cat.display, "facet_by": None},
            filters=" and ".join(words),
            matched=matched,
            with_values=matched,
            plotted=matched,
            sampled=False,
            summary=summary,
            notes=notes,
            caption=f"Fraction of objects per {cat.display} over {x_col.display}",
        )

    def _scatter3d(
        self,
        views: list[ProjectView],
        x: str | None,
        color_by: str | None,
        conditions: tuple[QueryCondition, ...],
    ) -> _Built:
        import pandas as pd

        from bfs2.analytics.explore.structured_query import build_where
        from bfs2.analytics.explore.views import ExploreError
        from bfs2.analytics.track_plots import ChartSpec, build_figure

        frames = []
        matched = with_values = 0
        sampled = []
        axes: dict[str, Any] = {}
        color = _column(views, color_by) if color_by else None
        _, _, words = build_where(views[0], conditions)
        for i, view in enumerate(views):
            if x:
                cx = _column([view], x).per_view[0]
            else:
                cx = next((c for c in view.columns if _CENTROID_X.search(c) and view.is_numeric(c)), "")
            if not _CENTROID_X.search(cx):
                raise ExploreError(
                    "scatter3d needs a centroid x column (x, e.g. gpu_centroid_x_um_C0_nuclei); its y and z twins "
                    "are found from it."
                )
            triple = [cx, cx.replace("centroid_x", "centroid_y", 1), cx.replace("centroid_x", "centroid_z", 1)]
            missing = [c for c in triple if c not in view.columns]
            if missing:
                raise ExploreError(f"No {', '.join(missing)} in {view.label}: 2D data has no 3D view.")
            axes = {"x": _display(view, triple[0]), "y": _display(view, triple[1]), "z": _display(view, triple[2])}
            cols = list(dict.fromkeys([*triple, *([color.per_view[i]] if color else []), "track_id"]))
            cols = [c for c in cols if c in view.columns or c == PROJECT]
            got = _object_rows(view, cols, frozenset(triple), conditions, triple)
            names = ["centroid_x", "centroid_y", "centroid_z", *(_display(view, c) for c in cols[3:])]
            frames.append(pd.DataFrame(got.rows, columns=names))
            matched += got.matched
            with_values += got.with_values
            if got.sampled:
                sampled.append(got.sampled)
        df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        notes = ["One marker per object at its centroid."]
        colour_map = _color_map(df[color.display]) if color is not None else {}
        if color is not None and colour_map is None:
            notes.append(f"color_by {color.display} has more than {MAX_COLOR_GROUPS} values; points are not coloured.")
            color = None
        spec = ChartSpec(
            chart_type="scatter3d",
            x="centroid_x",
            y="centroid_y",
            color_by=color.display if color else None,
            color_map=colour_map or {},
        )
        fig = build_figure(df, spec)
        fig.update_scenes(xaxis_title_text=axes["x"], yaxis_title_text=axes["y"], zaxis_title_text=axes["z"])
        if sampled:
            notes.append(f"Sampled to stay under {MAX_POINTS} values: " + "; ".join(sampled) + ".")
        summary: dict[str, Any] = {
            "chart_type": "scatter3d",
            "rows": len(df),
            "ranges": {
                axes[a]: [float(df[c].min()), float(df[c].max())]
                for a, c in zip(("x", "y", "z"), ("centroid_x", "centroid_y", "centroid_z"), strict=True)
                if len(df)
            },
        }
        if color is not None:
            counts = df[color.display].map(lambda v: "(none)" if pd.isna(v) else str(v)).value_counts()
            summary["objects_per_group"] = {str(k): int(v) for k, v in counts.items()}
        return _Built(
            figure=fig,
            axes={**axes, "color_by": color.display if color else None},
            filters=" and ".join(words),
            matched=matched,
            with_values=with_values,
            plotted=len(df),
            sampled=bool(sampled),
            summary=summary,
            notes=notes,
            caption=f"Object centroids in 3D{f' coloured by {color.display}' if color else ''}",
        )

    # ---------------------------------------------------------------- curve fit
    @structured_content_errors
    def bfs_fit_curve(
        self,
        x: str,
        y: str,
        model: FitModel,
        group_by: str | None = None,
        where: list[Condition] | None = None,
        per: Per = "replicate",
        log_x: bool | None = None,
        projects: list[str] | None = None,
        plot: bool = True,
        show_user: bool = True,
    ) -> CallToolResult:
        """Fit y against x (dose response, growth, kinetics) per group_by group, on the median per well or scene at each x (per='object' fits objects; its CIs are too narrow). x is a numeric column or a dose column such as a Metadata_ concentration ('10 uM', DMSO = 0); scene and object ids are refused. hill4 is 4PL (bottom, top, EC50, Hill slope). Returns per group each parameter as [value, 95% CI low, high], derived values (ec50, pec50, doubling or half time), R2, AICc, p against a flat line, the x range tested and flags explained (EC50 outside the range, no plateau, few doses, steep Hill); plot draws the fit over the points (log x for Hill models unless log_x says otherwise)."""
        import numpy as np
        import pandas as pd

        from bfs2.analytics.curve_fits import MODELS, FitOptions, fit_groups
        from bfs2.analytics.explore.structured_query import build_where
        from bfs2.analytics.explore.views import ExploreError, classify_column

        if model not in get_args(FitModel):
            raise ExploreError(f"Unknown model {model!r}; use one of {', '.join(get_args(FitModel))}.")
        if per not in ("object", "replicate"):
            raise ExploreError(f"per must be 'object' or 'replicate'; got {per!r}.")
        views = self._plot_views(projects)
        conditions = _conditions(where, None)
        x_col = _column(views, x)
        y_col = _column(views, y)
        if x_col.display != "timepoint" and classify_column(x_col.per_view[0]).family == "id":
            raise ExploreError(
                f"x={x_col.display} is an identifier, not a quantity; fit against a dose, time or measured column."
            )
        if not y_col.numeric:
            raise ExploreError(f"y must be a numeric column; {y_col.display} is text.")
        group = _column(views, group_by) if group_by else None
        if group is None and len(views) > 1:
            group = _Column(PROJECT, (PROJECT,) * len(views), False)
        dose = _is_dose(x_col)
        _, _, words = build_where(views[0], conditions)
        data, matched, replicate_name, notes = self._fit_points(views, x_col, y_col, group, dose, conditions, per)
        empty = f"No objects have both {x_col.display} and {y_col.display} with these filters."
        if data.empty:
            raise ExploreError(empty)

        dose_unit = None
        if dose:
            from bfs2.analytics.dose_response import parse_dose_column

            units = data["unit"] if data["unit"].notna().any() else None
            parsed = parse_dose_column(data["x"], units, column=x_col.display)
            data["x"] = parsed.doses
            dose_unit = parsed.unit
        else:
            data["x"] = pd.to_numeric(data["x"], errors="coerce")
        data["y"] = pd.to_numeric(data["y"], errors="coerce")
        data = data[np.isfinite(data["x"].to_numpy(float)) & np.isfinite(data["y"].to_numpy(float))]
        if data.empty:
            raise ExploreError(empty)
        group_key = "group" if group is not None else None
        if group_key:
            data = data.assign(group=data["group"].map(lambda v: "(none)" if pd.isna(v) else _group_text(v)))
            n_groups = data["group"].nunique()
            if n_groups > MAX_FIT_GROUPS:
                raise ExploreError(
                    f"group_by {group.display} has {n_groups} groups; fit at most {MAX_FIT_GROUPS} at once "
                    "(narrow it with where)."
                )
        options = FitOptions(dose_unit=dose_unit if dose_unit in _molar_units() else None)
        fits = fit_groups(data.reset_index(drop=True), "x", "y", group_key, [model], options=options)

        spec = MODELS[model]
        warnings = list(dict.fromkeys(notes))
        if per == "object":
            warnings.append(
                "Fitted to single objects: objects of one well or scene are not independent replicates, so these "
                "confidence intervals are too narrow. Use per='replicate' for inference."
            )
        if spec.family == "dose_response" or dose:
            few = sorted({f.group or "all" for f in fits if f.n_distinct_x and f.n_distinct_x < MIN_DOSE_LEVELS})
            if few:
                warnings.append(
                    f"Fewer than {MIN_DOSE_LEVELS} x levels in: {', '.join(few)}; the fit is weakly constrained."
                )
        if dose:
            from bfs2.analytics.dose_response import confounding_check

            batch_cols = [c for c in ("Metadata_Plate", "Metadata_Batch", PROJECT) if c in data.columns]
            confounded = confounding_check(data.rename(columns={"x": "dose"}), dose="dose", batch_columns=batch_cols)
            if confounded:
                warnings.append(
                    f"Each dose comes from a single {', '.join(confounded)}: a dose effect cannot be told apart from "
                    "a batch effect."
                )
        x_values = data["x"].to_numpy(float)
        payload: dict[str, Any] = {
            "ok": True,
            "x": x_col.display,
            "y": y_col.display,
            "model": model,
            "equation": spec.equation,
            "group_by": group.display if group is not None else None,
            "per": per,
            "replicate": replicate_name if per == "replicate" else None,
            "filters": " and ".join(words) or "none",
            "objects_matched": matched,
            "points": len(data),
            "dose_unit": dose_unit,
            "x_range_tested": {
                "min": float(np.min(x_values)),
                "min_above_zero": float(np.min(x_values[x_values > 0])) if np.any(x_values > 0) else None,
                "max": float(np.max(x_values)),
                "levels": int(np.unique(x_values).size),
            },
            "fits": [_fit_entry(f) for f in fits],
            "warnings": warnings,
        }
        if not plot:
            return content_result(_rounded(payload))
        group_label = group.display if group is not None else None
        fig = _fit_figure(data, fits, x_col.display, y_col.display, group_label, dose_unit, dose, model, log_x)
        rendered = _render(fig, 900, 520)
        payload["render"] = rendered.to_dict()
        image_note = _image_note(rendered)
        if image_note:
            payload["warnings"].append(image_note)
        caption = f"{spec.label} fit of {y_col.display} against {x_col.display}"
        return self.figure_reply(_rounded(payload), rendered.png, caption=caption, show_user=show_user)

    def _fit_points(
        self,
        views: list[ProjectView],
        x_col: _Column,
        y_col: _Column,
        group: _Column | None,
        dose: bool,
        conditions: tuple[QueryCondition, ...],
        per: str,
    ) -> tuple[pd.DataFrame, int, str | None, list[str]]:
        """The points to fit, as columns x, y, group, unit (+ batch columns, + project with several
        projects), the objects matched, the replicate column and notes.

        Per replicate there is one point per replicate at each x level; an x with more than
        :data:`MAX_X_LEVELS` values is a covariate, so each replicate is one point at its median x.
        """
        import pandas as pd

        from bfs2.analytics.explore.structured_query import build_where, replicate_column
        from bfs2.analytics.explore.views import MERGED

        frames = []
        matched = 0
        replicate_name = None
        notes: list[str] = []
        for i, view in enumerate(views):
            xn, yn = x_col.per_view[i], y_col.per_view[i]
            gn = group.per_view[i] if group is not None else None
            units = [f"{xn}Unit"] if dose and f"{xn}Unit" in view.columns else []
            batch = [c for c in ("Metadata_Plate", "Metadata_Batch") if c in view.columns]
            if per == "replicate":
                rep = replicate_column(view)
                replicate_name = rep
                where_sql, wparams, _ = build_where(view, conditions)
                levels = view.execute(
                    f"SELECT COUNT(DISTINCT {_expr(view, xn)[0]}) FROM {MERGED} "
                    f"WHERE ({where_sql}) AND {_present([xn, yn])}",
                    wparams,
                )[0][0]
                by_x = dose or not x_col.numeric or x_col.display == "timepoint" or levels <= MAX_X_LEVELS
                keys = [k for k in dict.fromkeys([*([gn] if gn else []), *([xn] if by_x else [])]) if k != rep]
                values = [yn] + ([] if by_x else [xn])
                # A batch column grouped by (group_by=Metadata_Plate) is already a key: carry it once.
                carried = [c for c in dict.fromkeys([*units, *batch]) if c != rep and c not in keys]
                got = _replicate_rows(view, rep, keys, values, conditions, [xn, yn], carried=carried)
                frame = pd.DataFrame(got.rows, columns=[rep, *keys, *values, *carried, "n_objects"])
                if not by_x:
                    notes.append(
                        f"x has more than {MAX_X_LEVELS} values, so each replicate is one point at its median x."
                    )
            else:
                cols = list(dict.fromkeys([xn, yn, *([gn] if gn else []), *units, *batch]))
                got = _object_rows(
                    view, cols, frozenset({yn} | ({xn} if x_col.numeric else set())), conditions, [xn, yn]
                )
                frame = pd.DataFrame(got.rows, columns=cols)
                if got.sampled:
                    notes.append(f"Fitted to a sample: {got.sampled}.")
            if gn == PROJECT:
                frame[PROJECT] = view.label
            points: dict[str, Any] = {
                "x": frame[xn],
                "y": frame[yn],
                "group": frame[gn] if gn else None,
                "unit": frame[units[0]] if units else None,
            }
            points.update({b: frame[b] for b in batch})
            if len(views) > 1:
                points[PROJECT] = view.label
            frames.append(pd.DataFrame(points))
            matched += got.matched
        data = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        return data, matched, replicate_name, notes


@dataclass
class _Built:
    """A figure and what the tool result says about it."""

    figure: Any
    axes: dict[str, Any]
    filters: str
    matched: int
    with_values: int
    plotted: int
    sampled: bool
    summary: dict[str, Any]
    notes: list[str]
    caption: str


def _caption(chart: str, y: str, x: str | None, color: str | None, views: Sequence[ProjectView]) -> str:
    text = f"{chart} of {y}"
    if x and chart not in ("histogram",):
        text += f" by {x}"
    if color and color != x:
        text += f", coloured by {color}"
    return f"{text} ({', '.join(v.label for v in views)})"


def _is_dose(column: _Column) -> bool:
    """A text x is a dose column; a numeric one when it is named like one (Metadata_, conc, dose)."""
    from bfs2.analytics.dose_response import dose_column_candidates

    return not column.numeric or bool(dose_column_candidates([column.display]))


def _molar_units() -> frozenset[str]:
    from bfs2.analytics.curve_fits import DOSE_UNITS

    return frozenset(DOSE_UNITS)


def _color_map(values: pd.Series) -> dict[str, str] | None:
    """A colour per distinct value (``str(value)``, as the builders look values up), in natural order.

    Missing values stay out (the builders draw them grey). ``None`` when there are more than
    :data:`MAX_COLOR_GROUPS` values: that column is continuous, not a grouping.
    """
    import plotly.express as px

    from bfs2.analytics.explore.structured_query import natural_key

    distinct = sorted({str(v) for v in values.dropna().unique()}, key=natural_key)
    if len(distinct) > MAX_COLOR_GROUPS:
        return None
    palette = px.colors.qualitative.Plotly + px.colors.qualitative.Alphabet
    return {v: palette[i % len(palette)] for i, v in enumerate(distinct)}


def _group_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _fit_figure(
    data: pd.DataFrame,
    fits: Sequence[CurveFit],
    x_name: str,
    y_name: str,
    group: str | None,
    dose_unit: str | None,
    dose: bool,
    model: str,
    log_x: bool | None,
) -> Any:
    """The points (one per replicate or object) with each group's fitted curve over them."""
    import numpy as np
    import pandas as pd

    from bfs2.analytics.curve_fits import MODELS
    from bfs2.analytics.track_plots import ChartSpec, add_fit_overlay, build_figure

    spec = MODELS[model]
    x = data["x"].to_numpy(float)
    positive = x > 0
    use_log = (spec.log_x_curve or (dose and spec.zero_dose_asymptote)) if log_x is None else log_x
    use_log = bool(use_log and positive.any())
    plot_x = x.copy()
    axis = None
    if use_log and dose:
        from bfs2.analytics.dose_response import dose_axis

        axis = dose_axis(x, dose_unit, label=x_name)
        if axis.vehicle_x is not None:
            plot_x[x == 0] = axis.vehicle_x
    elif use_log:
        plot_x[~positive] = np.nan
    points = data.assign(x=plot_x).rename(columns={"x": x_name, "y": y_name})
    colours = _color_map(pd.Series([f.group or "all" for f in fits])) or {}
    color_col = "group" if group else None
    chart = ChartSpec(
        chart_type="scatter", x=x_name, y=y_name, color_by=color_col, track_col="__none__", color_map=colours
    )
    fig = build_figure(points, chart)
    single = len(fits) == 1
    for fit in fits:
        if not fit.ok or not fit.x_curve:
            continue
        coeffs = dict(fit.params)
        if math.isfinite(fit.derived.get("ec50", math.nan)):
            coeffs["ec50"] = fit.derived["ec50"]
        stats = {"model": fit.label, "r2": fit.r2, "equation": spec.equation, "coeffs": coeffs}
        label = f"{fit.group}: {fit.label}" if fit.group else f"{fit.label} fit"
        add_fit_overlay(fig, fit.x_curve, fit.y_curve, label, fit=stats if single else None)
        if not single:
            fig.data[-1].line.color = colours.get(fit.group or "all")
    if axis is not None:
        fig.update_xaxes(
            type="log",
            tickvals=axis.tickvals,
            ticktext=axis.ticktext,
            range=list(axis.range_log10),
            title_text=axis.title,
        )
    elif use_log:
        fig.update_xaxes(type="log")
    if group:
        fig.update_layout(legend_title_text=group)
    return fig


__all__ = ["MAX_POINTS", "SAMPLE_SEED", "Condition", "PlotTools"]
