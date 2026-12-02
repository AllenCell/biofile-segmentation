"""The Data Viewer's embedding panel: PCA / UMAP / PaCMAP / t-SNE maps of the objects.

Seam contract (ROADMAP 2.2): :func:`components` returns the module-level components to put in the
layout once, :func:`register` registers every callback, and :func:`embedding_panel_body` builds
one panel's body (the ``"embedding"`` panel type, :data:`PANEL_TYPE`). Everything this module
reads from the rest of the app goes through ONE adapter, :func:`wiring_from_ctx`.

What the panel does:

- **Method**: PCA always; UMAP when ``umap-learn`` is importable, PaCMAP when ``pacmap`` is,
  t-SNE through scikit-learn. A missing library disables its method and shows the install hint.
- **Features**: every numeric feature, feature families (``feature_semantics``), or a custom
  list. **Scope**: all scenes, or the viewer's current scene. **Unit**: object, track (tracked
  projects) or site (more than one scene). **Max objects**: the sample cap.
- **Compute off the callback thread**: :class:`~bfs2.analytics.embedding_jobs.EmbeddingJobManager`
  runs one worker thread; the panel polls its status (including UMAP's first-run numba compile)
  and draws the map when it is done. PCA computes on its own; the other methods start on
  Compute, or at once when the map is cached. A cached map is reused instantly.
- **Filters never recompute the map**: points the viewer's filters exclude turn grey (or are
  hidden), and the selected tracks are drawn on top. ``Embed filtered objects only`` is the
  explicit way to embed a filtered subset.
- **Tabs**: Map, Variance (scree), Loadings (top loadings for a PC plus the share of each
  feature category), Features (what was kept and dropped, and why).
- **Selection**: a box or lasso selection maps back to object keys through
  ``curveNumber``/``pointIndex`` (never ``customdata``: Dash 4.5 drops numpy customdata from
  ``selectedData``) and is published in :data:`SELECTION_STORE`. A clicked point is published in
  :data:`FOCUS_STORE` and can be sent to napari.

Component ids: module-level ids start with ``dv-embed-``; per-panel ids are pattern-matching
``{"type": "dv-embed-<part>", "panel": <panel id>}`` (:func:`panel_id_for`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from bfs2.analytics import embedding as emb
from bfs2.analytics import embedding_plots as eplots
from bfs2.analytics import feature_semantics as fsem
from bfs2.analytics.dataset_traits import natural_sort_key
from bfs2.analytics.embedding_jobs import KEY_DIR_CHARS, EmbeddingJobManager, default_cache_root
from bfs2.analytics.multi_store import encode_scene
from bfs2.analytics.store_embedding import is_prediction_column
from bfs2.analytics.store_filters import FilterSpec, spec_scene, without_track_ids
from bfs2.analytics.track_data import norm_scene_value
from bfs2.analytics.track_plots import point_scenes
from bfs2.ui.dashboard.panel_render import named_input_fanout_js

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SETTINGS",
    "FOCUS_STORE",
    "PANEL_TYPE",
    "SELECTION_STORE",
    "EmbeddingPanelRuntime",
    "EmbeddingWiring",
    "build_embedding_config",
    "components",
    "default_embedding_config",
    "embedding_panel_body",
    "feature_columns_for",
    "focus_scene",
    "is_drawn_selection",
    "merge_embedding_settings",
    "method_options",
    "normalize_settings",
    "panel_id_for",
    "panel_types",
    "register",
    "selection_payload",
    "status_progress",
    "status_text",
    "unit_options",
    "wiring_from_ctx",
]

PANEL_TYPE = "embedding"
ID_PREFIX = "dv-embed"
#: Module-level store holding the latest box/lasso selection of any embedding panel (see
#: :func:`selection_payload`), or None once that panel's selection is cleared.
SELECTION_STORE = f"{ID_PREFIX}-selection"
#: Module-level store holding the latest clicked point of any embedding panel.
FOCUS_STORE = f"{ID_PREFIX}-focus"
#: Each panel's own input store (``dv-embed-in``): the app's filter inputs, copied in by one
#: clientside fan-out (:func:`bfs2.ui.dashboard.panel_render.named_input_fanout_js`). The
#: compute and map callbacks take ONLY per-panel Inputs, so Dash drops one queued for a panel
#: a mode switch removed instead of raising "A nonexistent object was used in an Input"
#: (see :data:`bfs2.ui.dashboard.panel_render.PANEL_INPUT_TYPE`).
INPUT_PART = "in"

FEATURE_MODES = ("all", "families", "custom")
SCOPES = ("all", "current")
POLL_MS = 500
_VIEW_CACHE = 16
_LOADING_PCS = 10
_CSS_SAFE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")

DEFAULT_SETTINGS: dict[str, Any] = {
    "method": "pca",
    "features": "all",
    "families": list(fsem.PROFILE_FAMILIES),
    "custom": [],
    "scope": "all",
    "unit": "object",
    "max_objects": None,
    "color": None,
    "hide_filtered": False,
    "n_neighbors": 15,
    "min_dist": 0.1,
    "perplexity": 30.0,
    "balance_categories": True,
    "filtered_only": False,
    "deterministic": False,
    "tab": "map",
    "loadings_pc": 1,
    "settings_open": False,
}
# The settings a control edits, in the order register() lists their Inputs: (key, part, property).
_COMPUTE_CONTROLS: tuple[tuple[str, str, str], ...] = (
    ("method", "method", "value"),
    ("features", "features", "value"),
    ("families", "families", "value"),
    ("custom", "custom", "value"),
    ("scope", "scope", "value"),
    ("unit", "unit", "value"),
    ("max_objects", "cap", "value"),
    ("n_neighbors", "neighbors", "value"),
    ("min_dist", "mindist", "value"),
    ("perplexity", "perplexity", "value"),
    ("balance_categories", "balance", "checked"),
    ("filtered_only", "filtered", "checked"),
    ("deterministic", "deterministic", "checked"),
)
_DISPLAY_CONTROLS: tuple[tuple[str, str, str], ...] = (
    ("color", "color", "value"),
    ("hide_filtered", "hide", "checked"),
    ("tab", "tabs", "value"),
    ("loadings_pc", "pc", "value"),
    ("settings_open", "settings", "opened"),
)
_FIRST_RUN_HINT = {"umap": "~20-30 s", "pacmap": "~20-30 s"}
_DROP_REASONS = {
    "identifier": "Identifiers and labels",
    "tracking": "Tracking statistics (track unit only)",
    "family": "Outside the selected feature families",
    "position": "Position (where an object sits, not what it is)",
    "category": "Outside the selected categories",
    "channel": "Outside the selected channels",
    "compartment": "Outside the selected compartments",
    "missing_values": "Too many missing values",
    "constant": "Constant over these objects",
    "correlated": "Correlated with a kept feature",
}
_NONLINEAR_CAPTION = (
    "UMAP, PaCMAP and t-SNE keep neighbourhoods, not distances or cluster sizes. Use PCA for quantitative claims."
)


def panel_id_for(part: str, panel_id: Any) -> dict[str, Any]:
    """The pattern-matching id of one per-panel component: ``{"type": "dv-embed-<part>", "panel": id}``."""
    return {"type": f"{ID_PREFIX}-{part}", "panel": panel_id}


def panel_types() -> tuple[str, ...]:
    """The panel types this module adds to the viewer's "Add panel" menu."""
    return (PANEL_TYPE,)


# ---------------------------------------------------------------------------
# App adapter: the only code that knows how the rest of the viewer is wired.
# ---------------------------------------------------------------------------


@dataclass
class EmbeddingWiring:
    """What the panel needs from the viewer, resolved once by :func:`wiring_from_ctx`."""

    store: Any
    project_root: str = ""
    #: ``(name, dash.Input)`` pairs whose values ``filter_spec_fn`` turns into the viewer's filter.
    filter_inputs: tuple[tuple[str, Any], ...] = ()
    filter_spec_fn: Callable[[dict[str, Any]], FilterSpec] | None = None
    #: ``color_map_fn(column) -> {value: colour}``, so classes keep the main chart's colours.
    color_map_fn: Callable[[str], Mapping[str, str]] | None = None
    #: ``push_to_napari(scene, track_ids, timepoint=None, zoom=False, select_cell=False)``.
    push_to_napari: Callable[..., Any] | None = None
    manager: EmbeddingJobManager | None = None

    def spec(self, values: Mapping[str, Any]) -> FilterSpec:
        """The viewer's current filter (an empty one when the viewer supplies no filter function)."""
        if self.filter_spec_fn is None:
            return FilterSpec()
        try:
            spec = self.filter_spec_fn(dict(values))
        except Exception:  # a half-initialized rail must not take the panel down
            logger.exception("Embedding panel: the viewer's filter function failed; drawing unfiltered")
            return FilterSpec()
        return spec if spec is not None else FilterSpec()


def wiring_from_ctx(ctx: Any) -> EmbeddingWiring:
    """Resolve the viewer's extension ctx (duck-typed) into :class:`EmbeddingWiring`.

    Reads ``ctx.store`` (required) and, when present: ``ctx.cfg.project_root`` (the cache lives
    under ``<project_root>/.data_viewer/cache/embeddings``; default: the store's project root),
    ``ctx.filter_inputs``, ``ctx.filter_spec_fn``, ``ctx.color_map_fn``, ``ctx.push_to_napari``
    and ``ctx.embedding_manager`` (an existing job manager to share, e.g. with the assistant).
    This is the one function the integration step adapts.

    The viewer's :class:`~bfs2.ui.dashboard.context.ViewerContext` has no ``filter_inputs``:
    every view takes the one ``dv-filter-state`` store, so for it the panel's filter Inputs are
    that store and ``dv-store-rev`` (a rebuilt store), and its filter function turns the
    filter-state payload into the shared FilterSpec.
    """
    store = ctx.store
    cfg = getattr(ctx, "cfg", None)
    sources = getattr(store, "sources", None)
    root = getattr(cfg, "project_root", "") or getattr(sources, "project_root", "") or ""
    filter_inputs = tuple(getattr(ctx, "filter_inputs", ()) or ())
    filter_spec_fn = getattr(ctx, "filter_spec_fn", None)
    if not filter_inputs and callable(getattr(ctx, "filter_state", None)):
        filter_inputs, filter_spec_fn = _viewer_filter(ctx)
    return EmbeddingWiring(
        store=store,
        project_root=str(root),
        filter_inputs=filter_inputs,
        filter_spec_fn=filter_spec_fn,
        color_map_fn=getattr(ctx, "color_map_fn", None),
        push_to_napari=getattr(ctx, "push_to_napari", None),
        manager=getattr(ctx, "embedding_manager", None),
    )


def _viewer_filter(vctx: Any) -> tuple[tuple[tuple[str, Any], ...], Callable[[dict[str, Any]], FilterSpec]]:
    """The panel's filter Inputs and filter function in the viewer: the ``dv-filter-state`` store
    and ``dv-store-rev``.

    The filter function reads the payload through ``vctx.filter_state`` and builds the spec with
    ``vctx.filter_spec``, the same path every other view takes; before the collector's first run
    the payload is empty and the map is drawn unfiltered. ``dv-store-rev`` changes no filter: a
    classifier change, a saved plate map or a compare-projects update swaps the store without
    touching the filter state, and the bump makes the panel resubmit against the new store and
    recolour from it. The map key changes only when the files the map is computed from did
    (:meth:`~bfs2.analytics.store_embedding.StoreEmbeddingMixin.embedding_signature`): a
    classifier switch or a plate-map save keeps the map.
    """
    from dash import Input

    from bfs2.ui.dashboard.filter_state import FILTER_STATE_ID
    from bfs2.ui.dashboard.plate_map_panel import STORE_REV_ID

    def spec_fn(values: dict[str, Any]) -> FilterSpec:
        state = vctx.filter_state(values.get("filter_state"))
        return FilterSpec() if state is None else vctx.filter_spec(state)

    return (("filter_state", Input(FILTER_STATE_ID, "data")), ("store_rev", Input(STORE_REV_ID, "data"))), spec_fn


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def method_options() -> list[dict[str, Any]]:
    """SegmentedControl data for the methods; a method whose library is missing is disabled."""
    out = []
    for method in emb.EMBEDDING_METHODS:
        ok, hint = emb.method_available(method)
        out.append({"value": method, "label": emb.METHOD_LABELS[method], "disabled": not ok, "hint": hint})
    return out


def _is_tracked(store: Any) -> bool:
    sources = getattr(store, "sources", None)
    return bool(getattr(sources, "lut_globs", None))


def _scene_count(store: Any) -> int:
    return len(store.scenes())


def unit_options(store: Any) -> list[dict[str, str]]:
    """Units the project supports: object always, track when tracked, site when it has >1 scene."""
    out = [{"value": "object", "label": "Object"}]
    if _is_tracked(store):
        out.append({"value": "track", "label": "Track (median per track)"})
    if _scene_count(store) > 1:
        out.append({"value": "site", "label": "Site (median per scene)"})
    return out


def default_embedding_config(store: Any) -> dict[str, Any]:
    """Panel settings for a new embedding panel on ``store``'s project.

    A tracked timelapse opens on the current scene; an untracked plate (or any other project)
    on all scenes. Points are coloured by the predicted class when a classifier labelled any
    (asked through a store method, which the viewer's store proxy locks).
    """
    from bfs2.ui.dashboard.plate_map_panel import store_has_predictions

    settings = dict(DEFAULT_SETTINGS)
    settings["scope"] = "current" if _is_tracked(store) and _scene_count(store) > 1 else "all"
    settings["color"] = "predicted_class" if store_has_predictions(store) else None
    return settings


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _as_number(value: Any, default: float, lo: float, hi: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    number = max(number, lo)
    return min(number, hi) if hi is not None else number


def normalize_settings(raw: Mapping[str, Any] | None, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``raw`` panel settings with every key present and every value valid (bad values fall back)."""
    base = dict(DEFAULT_SETTINGS)
    base.update(defaults or {})
    raw = dict(raw or {})
    out = dict(base)
    method = raw.get("method", base["method"])
    out["method"] = method if method in emb.EMBEDDING_METHODS else "pca"
    features = raw.get("features", base["features"])
    out["features"] = features if features in FEATURE_MODES else "all"
    families = raw.get("families", base["families"])
    families = [families] if isinstance(families, str) else list(families or [])
    out["families"] = [f for f in families if f in fsem.MEASUREMENT_FAMILIES] or list(fsem.PROFILE_FAMILIES)
    custom = raw.get("custom", base["custom"])
    out["custom"] = [str(c) for c in ([custom] if isinstance(custom, str) else (custom or []))]
    scope = raw.get("scope", base["scope"])
    out["scope"] = scope if scope in SCOPES else "all"
    unit = raw.get("unit", base["unit"])
    out["unit"] = unit if unit in emb.EMBEDDING_UNITS else "object"
    hard_max = emb.EMBEDDING_OBJECT_CAPS[out["method"]][1]
    cap = raw.get("max_objects", base["max_objects"])
    out["max_objects"] = None if cap in (None, "") else int(_as_number(cap, 0, 1, hard_max)) or None
    color = raw.get("color", base["color"])
    out["color"] = str(color) if color else None
    out["hide_filtered"] = _as_bool(raw.get("hide_filtered"), bool(base["hide_filtered"]))
    out["n_neighbors"] = int(_as_number(raw.get("n_neighbors"), base["n_neighbors"], 2, 200))
    out["min_dist"] = _as_number(raw.get("min_dist"), base["min_dist"], 0.0, 1.0)
    out["perplexity"] = _as_number(raw.get("perplexity"), base["perplexity"], 2.0, 100.0)
    for key in ("balance_categories", "filtered_only", "deterministic", "settings_open"):
        out[key] = _as_bool(raw.get(key), bool(base[key]))
    tab = raw.get("tab", base["tab"])
    out["tab"] = tab if tab in ("map", "variance", "loadings", "features") else "map"
    out["loadings_pc"] = int(_as_number(raw.get("loadings_pc"), 1, 1, 50))
    return out


def merge_embedding_settings(
    panels: Sequence[Mapping[str, Any]] | None, config_ids: Sequence[Any], config_values: Sequence[Any]
) -> list[dict[str, Any]]:
    """``panels`` (the viewer's panel model) with each embedding panel's live settings under ``"embedding"``.

    ``config_ids`` / ``config_values`` are the ``State({"type": "dv-embed-config", "panel": ALL}, "id")``
    and ``"data"`` lists, read when a preset or view is saved.
    """
    by_panel = {
        str(cid.get("panel")): normalize_settings(value)
        for cid, value in zip(config_ids or [], config_values or [], strict=False)
        if isinstance(cid, Mapping) and isinstance(value, Mapping)
    }
    out = []
    for panel in panels or []:
        entry = dict(panel)
        if str(entry.get("id")) in by_panel:
            entry["embedding"] = by_panel[str(entry["id"])]
        out.append(entry)
    return out


def feature_columns_for(store: Any, settings: Mapping[str, Any]) -> list[str]:
    """The candidate feature columns the settings select (``all``, ``families`` or ``custom``)."""
    numeric = list(store.numeric_feature_columns())
    mode = settings.get("features", "all")
    if mode == "families":
        families = [f for f in settings.get("families") or [] if f in fsem.MEASUREMENT_FAMILIES]
        return fsem.measurement_columns(numeric, families or fsem.PROFILE_FAMILIES)
    if mode == "custom":
        available = set(numeric)
        return [c for c in dict.fromkeys(settings.get("custom") or []) if c in available]
    return numeric


def _drop_scene(spec: FilterSpec) -> FilterSpec:
    return replace(spec, scene=None) if getattr(spec, "scene", None) else spec


def _without_selections(spec: FilterSpec) -> FilterSpec:
    """``spec`` without the track and object selections: a selection is highlighted, never a filter
    here (a lasso on this map writes the object selection, which must not grey its own map)."""
    return replace(without_track_ids(spec), object_keys=())


def highlight_spec(spec: FilterSpec | None, scope: str) -> FilterSpec:
    """The filter that decides which points are grey: the viewer's filter without the track and
    object selections (drawn as a highlight instead) and, for an all-scenes map, without the scene."""
    spec = _without_selections(spec or FilterSpec())
    return _drop_scene(spec) if scope == "all" else spec


def build_embedding_config(settings: Mapping[str, Any], spec: FilterSpec | None) -> emb.EmbeddingConfig:
    """The ``EmbeddingConfig`` for the panel settings and the viewer's current filter.

    Scope ``current`` embeds the filter's scene; ``filtered_only`` embeds the objects the filter
    keeps (its track selection excluded, which only highlights).
    """
    s = normalize_settings(settings)
    scene = spec_scene(spec) if spec is not None and s["scope"] == "current" else None
    filtered = s["filtered_only"] and spec is not None
    return emb.EmbeddingConfig(
        method=s["method"],
        unit=s["unit"],
        scene=scene or None,
        balance_categories=s["balance_categories"],
        max_objects=s["max_objects"],
        filtered_only=filtered,
        filter_spec=_drop_scene(_without_selections(spec)) if filtered and spec is not None else None,
        n_neighbors=s["n_neighbors"],
        min_dist=s["min_dist"],
        perplexity=s["perplexity"],
        deterministic=s["deterministic"],
    )


def status_text(status: Mapping[str, Any]) -> str:
    """One line for the panel's status: what is running (with elapsed seconds) or what was drawn."""
    state = status.get("state")
    method = str(status.get("method") or "pca")
    label = emb.METHOD_LABELS.get(method, method)
    elapsed = float(status.get("elapsed_s") or 0.0)
    if state == "pending":
        hint = _FIRST_RUN_HINT.get(method) if not emb.is_warm(method, bool(status.get("deterministic"))) else None
        first = f" (first run compiles for {hint})" if hint else ""
        return f"Press Compute to run {label}{first}."
    if state == "queued":
        return f"{label}: queued…"
    if state == "running":
        stage = str(status.get("stage") or "starting")
        if stage.startswith("compiling"):
            hint = _FIRST_RUN_HINT.get(method, "")
            return f"Compiling {label} (first run this session{', ' + hint if hint else ''})… {elapsed:.0f} s"
        return f"{label}: {stage}… {elapsed:.0f} s"
    if state == "done":
        n = int(status.get("n_embedded") or 0)
        unit = str(status.get("unit") or "object")
        if status.get("cache_hit"):
            return f"{label} · {n:,} {unit}s · cached"
        timings = status.get("timings") or {}
        total = sum(float(v) for v in timings.values()) if timings else elapsed
        return f"{label} · {n:,} {unit}s · {total:.1f} s"
    if state in ("error", "interrupted"):
        return f"{label} failed: {status.get('message') or 'unknown error'}"
    if state == "superseded":
        return f"{label}: replaced by a newer request."
    return ""


def status_progress(status: Mapping[str, Any]) -> tuple[int, bool, str]:
    """``(value, animated, colour)`` for the panel's progress bar."""
    state = status.get("state")
    if state in ("queued", "running"):
        return 100, True, "indigo"
    if state == "done":
        return 100, False, "teal"
    if state in ("error", "interrupted"):
        return 100, False, "red"
    return 0, False, "gray"


def _python(value: Any) -> Any:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def selection_payload(
    panel_id: Any, unit: str, rows: pd.DataFrame, map_key: str = "", max_keys: int | None = None
) -> dict[str, Any]:
    """What a box/lasso selection publishes in :data:`SELECTION_STORE`.

    ``object_keys`` holds one list per selected object in ``key_columns`` order
    (``[dataset_id,] scene_key, timepoint, object_id``; object unit only), ``track_ids`` the
    selected tracks and ``scenes`` their scenes (``<dataset_id>::<scene_key>`` in a
    comparison, like the scene picker), so the viewer can turn it into an object-key
    filter, a track selection or a napari focus.

    ``object_keys`` keeps the first ``max_keys`` objects (default: the viewer's object
    selection cap, ``selection.OBJECT_KEYS_MAX``), which is all the object selection
    keeps; ``n_keys`` counts every selected object, so the selection chip and the capped
    notice still say how many were drawn round. Sending every key made a 69,000-object
    box on the lattice several MB, through four callback payloads, per selection.
    """
    if max_keys is None:
        # selection imports panels, which imports this module: read the cap at call time.
        from bfs2.ui.dashboard.selection import OBJECT_KEYS_MAX

        max_keys = OBJECT_KEYS_MAX
    key_columns = [c for c in ("dataset_id", "scene_key", "timepoint", "object_id") if c in rows.columns]
    payload: dict[str, Any] = {
        "source": "embedding",
        "panel": panel_id,
        "unit": unit,
        "map": map_key[:KEY_DIR_CHARS],
        "n": len(rows),
        "key_columns": key_columns if unit == "object" else [],
        "object_keys": [],
        "n_keys": 0,
        "track_ids": [],
        "scenes": [],
    }
    if unit == "object" and {"scene_key", "object_id"} <= set(key_columns):
        values = rows[key_columns].iloc[:max_keys].astype(object).to_numpy().tolist()
        payload["object_keys"] = [[_python(v) for v in row] for row in values]
        payload["n_keys"] = len(rows)
    if "track_id" in rows.columns:
        tracks = pd.to_numeric(rows["track_id"], errors="coerce").dropna().astype(np.int64)
        payload["track_ids"] = sorted({int(t) for t in tracks})
    if "scene_key" in rows.columns:
        payload["scenes"] = sorted({str(s) for s in point_scenes(rows) if s is not None}, key=natural_sort_key)
    return payload


def focus_payload(panel_id: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    """What a clicked point publishes in :data:`FOCUS_STORE`."""
    out: dict[str, Any] = {"source": "embedding", "panel": panel_id}
    for column in ("dataset_id", "scene_key", "timepoint", "object_id", "track_id"):
        out[column] = _python(row.get(column)) if column in row else None
    return out


def focus_scene(focus: Mapping[str, Any] | None) -> str | None:
    """The scene of a clicked point: its ``scene_key``, or ``<dataset_id>::<scene_key>`` in a
    comparison, which is what the napari router opens the point's own project by."""
    focus = focus or {}
    scene, dataset = focus.get("scene_key"), focus.get("dataset_id")
    if scene is None:
        return None
    return encode_scene(str(dataset), str(scene)) if dataset is not None else str(scene)


def focus_text(focus: Mapping[str, Any] | None) -> str:
    if not focus:
        return ""
    parts = [focus_scene(focus) or ""]
    if focus.get("timepoint") is not None:
        parts.append(f"t {focus['timepoint']}")
    if focus.get("object_id") is not None:
        parts.append(f"object {focus['object_id']}")
    if focus.get("track_id") is not None:
        parts.append(f"track {focus['track_id']}")
    return "Clicked: " + " · ".join(p for p in parts if p)


def _short_label(column: str) -> str:
    return fsem.classify_column(column).short_label or column


def _spec_active(spec: FilterSpec) -> bool:
    return spec != FilterSpec()


def css_safe_uids(fig: Any) -> Any:
    """Give every trace a ``uid`` that is a valid CSS class name, in place.

    Plotly builds selectors such as ``.cb<uid>`` from the trace uid when it cleans up a
    colorbar, and ``embedding_plots`` names its groups ``group:<value>``: switching the colour
    from a class to a numeric feature then threw ``'.cbgroup:apoptotic' is not a valid
    selector`` inside ``Plotly.react`` and the map stopped updating. The uid stays derived
    from the original, so a group keeps its identity across redraws.
    """
    for trace in fig.data:
        uid = getattr(trace, "uid", None)
        if uid and not _CSS_SAFE.fullmatch(str(uid)):
            trace.uid = "u" + hashlib.sha1(str(uid).encode("utf-8")).hexdigest()[:12]
    return fig


# ---------------------------------------------------------------------------
# Runtime (one per viewer process): jobs, server-side figure state, selections
# ---------------------------------------------------------------------------


@dataclass
class _MapView:
    """The rows one rendered map draws, so a selection maps back without trusting the browser."""

    key: str
    unit: str
    frame: pd.DataFrame
    slices: eplots.EmbeddingSlices


@dataclass
class _Rendered:
    figure: Any
    badge: str
    rev: str | None
    caption: str = ""


@dataclass
class EmbeddingPanelRuntime:
    """The callback logic, testable without Dash. :func:`register` binds one instance to the app."""

    wiring: EmbeddingWiring
    manager: EmbeddingJobManager | None = None
    _columns: dict[str, set[str]] = field(default_factory=dict)
    _views: OrderedDict[tuple[str, str], _MapView] = field(default_factory=OrderedDict)
    _selections: dict[str, pd.DataFrame] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.manager is None:
            self.manager = self.wiring.manager or EmbeddingJobManager(
                default_cache_root(self.wiring.project_root or "."),
                self._supply,
                signature_fn=self._signature,
            )

    @property
    def store(self) -> Any:
        return self.wiring.store

    @property
    def jobs(self) -> EmbeddingJobManager:
        assert self.manager is not None
        return self.manager

    # -- job manager hooks (run on the worker thread) -----------------------
    def _signature(self, config: emb.EmbeddingConfig) -> Any:
        """The files ``config``'s map is computed from (the store's ``embedding_signature``)."""
        signature = getattr(self.store, "embedding_signature", None)
        if callable(signature):
            return signature(config)
        sources = getattr(self.store, "sources", None)
        return getattr(sources, "mtime_signature", None)

    @staticmethod
    def _config_key(config: emb.EmbeddingConfig) -> str:
        return json.dumps(emb.config_to_dict(config), sort_keys=True, default=repr)

    def _supply(self, config: emb.EmbeddingConfig) -> tuple[pd.DataFrame, int]:
        """Rows for a job: only the columns its panels asked for (every numeric one when unknown)."""
        with self._lock:
            columns = self._columns.get(self._config_key(config))
        return self.store.embedding_frame_for(config, columns=sorted(columns) if columns else None)

    def _remember_columns(self, config: emb.EmbeddingConfig, columns: Sequence[str]) -> None:
        with self._lock:
            self._columns.setdefault(self._config_key(config), set()).update(columns)

    # -- submit / poll ------------------------------------------------------
    def config_for(
        self, settings: Mapping[str, Any], spec: FilterSpec | None
    ) -> tuple[emb.EmbeddingConfig | None, list[str], str | None]:
        """``(config, candidate columns, error)`` for the settings; ``error`` explains a refusal."""
        s = normalize_settings(settings)
        ok, hint = emb.method_available(s["method"])
        if not ok:
            return None, [], hint
        # The classifier's outputs are never embedded, and leaving them out of the candidates
        # keeps the map's key when a compared classifier run adds or drops its conf__ column.
        columns = [c for c in feature_columns_for(self.store, s) if not is_prediction_column(c)]
        if len(columns) < 2 and s["features"] == "all":
            return None, columns, f"The project has {len(columns)} numeric feature(s); an embedding needs at least two."
        if len(columns) < 2:
            what = "custom feature list" if s["features"] == "custom" else "selected feature families"
            return None, columns, f"The {what} has {len(columns)} usable numeric feature(s); pick at least two."
        try:
            return build_embedding_config(s, spec), columns, None
        except ValueError as exc:
            return None, columns, str(exc)

    def submit(
        self,
        panel_id: str,
        settings: Mapping[str, Any],
        spec: FilterSpec | None,
        *,
        force: bool = False,
        current: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """The panel's new job, or None when nothing changed.

        PCA is submitted at once; another method only on ``force`` (Compute) or when its map is
        already cached, so changing a setting never starts a minute-long layout by itself.
        ``force`` always returns the job, even an unchanged one: Compute after a failed job
        reruns it, and the panel must poll that run.
        """
        cfg, columns, error = self.config_for(settings, spec)
        method = normalize_settings(settings)["method"]
        if cfg is None:
            refused = {"key": None, "method": method, "error": error, "pending": False}
            return None if current and current.get("error") == error and not force else refused
        key = self.jobs.key_for(cfg, columns)
        if current and current.get("key") == key and not force and not current.get("error"):
            if not current.get("pending"):
                return None
        job: dict[str, Any] = {
            "key": key,
            "method": cfg.method,
            "unit": cfg.unit,
            "deterministic": cfg.deterministic,
            "error": None,
            "pending": False,
        }
        cached = self.jobs.status(key).get("state") == "done"
        if cfg.method == "pca" or force or cached:
            self._remember_columns(cfg, columns)
            self.jobs.submit(cfg, columns=columns, slot=str(panel_id))
        else:
            job["pending"] = True
        if current and current == job and not force:
            return None
        return job

    def poll(self, job: Mapping[str, Any] | None) -> dict[str, Any]:
        """The status of the panel's job (``pending`` while a method waits for Compute)."""
        if not job:
            return {"state": "unknown"}
        if job.get("error"):
            return {"state": "error", "message": job["error"], "method": job.get("method")}
        key = job.get("key")
        if not key:
            return {"state": "unknown"}
        status = dict(self.jobs.status(key))
        if job.get("pending") and status.get("state") not in ("done", "queued", "running"):
            status = {"state": "pending"}
        status["method"] = status.get("method") or job.get("method")
        status["unit"] = job.get("unit", "object")
        status["deterministic"] = job.get("deterministic", False)
        return status

    # -- rendering ----------------------------------------------------------
    def _remember_view(self, panel_id: str, view: _MapView) -> str:
        """Keep ``view`` under a new rev, dropping the oldest views past :data:`_VIEW_CACHE`.

        A panel's newest view is the map it shows, which its next selection maps back
        through, so another panel's redraws never drop it (unless every view kept is
        some panel's newest).
        """
        rev = uuid.uuid4().hex[:12]
        with self._lock:
            self._views[(str(panel_id), rev)] = view
            while len(self._views) > _VIEW_CACHE:
                newest = dict(self._views.keys())  # (panel, rev) in insertion order: each panel's last rev wins
                stale = next((key for key in self._views if newest[key[0]] != key[1]), None)
                if stale is None:
                    self._views.popitem(last=False)
                else:
                    del self._views[stale]
        return rev

    def view(self, panel_id: str, rev: str | None) -> _MapView | None:
        if not rev:
            return None
        with self._lock:
            return self._views.get((str(panel_id), str(rev)))

    def render_map(
        self, panel_id: str, result: Mapping[str, Any] | None, settings: Mapping[str, Any], spec: FilterSpec | None
    ) -> _Rendered:
        """The map figure for the panel's finished result, coloured and greyed by the viewer's filter."""
        empty = pd.DataFrame({"x": [], "y": []})
        key = (result or {}).get("key")
        cached = self.jobs.result(key) if key else None
        if cached is None:
            message = "Computing the embedding…" if key else "No embedding yet"
            fig, _ = eplots.build_embedding_figure(empty, empty_message=message)
            return _Rendered(fig, "", None)
        s = normalize_settings(settings)
        coords = cached.coords
        meta = cached.meta
        config = meta.get("config") or {}
        method = str(config.get("method") or "pca")
        unit = str(config.get("unit") or "object")
        key_cols = [c for c in emb.KEY_COLUMNS if c in coords.columns]
        frame = coords[[*key_cols, "x", "y"]].copy()
        hl = highlight_spec(spec, "current" if config.get("scene") else "all")
        color = s["color"]
        if color and color not in set(self.store.all_columns()):
            color = None
        wanted = [color] if color and color not in frame.columns else []
        in_filter = None
        active = _spec_active(hl)
        if wanted or active:
            rows = self.store.object_rows_for_keys(frame[key_cols], wanted, hl if active else None, unit=unit)
            for column in wanted:
                frame[column] = rows[column].to_numpy()
            if active:
                in_filter = rows["__in_filter"].to_numpy(dtype=bool)
        highlight = None
        track_ids = tuple(getattr(spec, "track_ids", ()) or ())
        if track_ids and "track_id" in frame.columns:
            highlight = pd.to_numeric(frame["track_id"], errors="coerce").isin([int(t) for t in track_ids]).to_numpy()
            # Track ids are numbered per scene: on a map of several scenes, the selected
            # tracks are those of the viewer's scene (as the store's filter reads them).
            track_scene = spec_scene(spec) if spec is not None else None
            if track_scene and "scene_key" in frame.columns:
                selected_scene = norm_scene_value(track_scene)
                highlight = highlight & np.array(
                    [norm_scene_value(s) == selected_scene for s in point_scenes(frame)], dtype=bool
                )
        color_map = None
        if color and self.wiring.color_map_fn is not None and not pd.api.types.is_numeric_dtype(frame[color]):
            try:
                color_map = dict(self.wiring.color_map_fn(color) or {})
            except Exception:
                logger.exception(f"Embedding panel: colour map for {color!r} failed; using the default palette")
        n = len(frame)
        fig, slices = eplots.build_embedding_figure(
            frame,
            color=color,
            color_map=color_map,
            in_filter=in_filter,
            highlight_mask=highlight,
            hide_filtered=s["hide_filtered"],
            marker_size=3.0 if n > 50_000 else 4.0 if n > 10_000 else 5.0,
            axis_titles=eplots.embedding_axis_titles(method, meta.get("explained_variance_ratio")),
            label_fn=_short_label,
            empty_message="No objects were embedded",
        )
        css_safe_uids(fig).update_layout(uirevision=key, margin={"l": 50, "r": 10, "t": 10, "b": 40})
        rev = self._remember_view(panel_id, _MapView(key=str(key), unit=unit, frame=frame, slices=slices))
        n_total = int(meta.get("n_total", n))
        n_features = len(meta.get("features_used") or [])
        # A comparison's scenes are <dataset_id>::<scene_key>: S0 of two projects is two scenes.
        scenes = (
            len({scene for scene in point_scenes(frame) if scene is not None}) if "scene_key" in frame.columns else 1
        )
        shown = f"{n:,} of {n_total:,}" if n != n_total else f"{n:,}"
        badge = f"{shown} {unit}s · {scenes} scene{'s' if scenes != 1 else ''} · {n_features} features"
        if in_filter is not None:
            badge += f" · {int(in_filter.sum()):,} in filter"
        caption = "" if method == "pca" else _NONLINEAR_CAPTION
        return _Rendered(fig, badge, rev, caption)

    def tab_content(self, result: Mapping[str, Any] | None, tab: str, pc: int = 1) -> dict[str, Any]:
        """The figures and report of the Variance, Loadings and Features tabs (only ``tab``'s)."""
        key = (result or {}).get("key")
        cached = self.jobs.result(key) if key else None
        if cached is None:
            return {}
        meta = cached.meta
        method = str((meta.get("config") or {}).get("method") or "pca")
        evr = list(meta.get("explained_variance_ratio") or [])
        if tab == "variance":
            caption = eplots.variance_caption(evr)
            if method != "pca":
                caption = f"PCA before {emb.METHOD_LABELS[method]}: {caption}. {_NONLINEAR_CAPTION}"
            return {"scree": eplots.build_scree_figure(evr), "caption": caption}
        if tab == "loadings":
            features = list(meta.get("features_used") or [])
            categories = list(meta.get("categories") or [emb.feature_category(f) for f in features])
            components = np.asarray(meta.get("components") or np.zeros((0, len(features))), dtype=np.float64)
            listed = min(int(components.shape[0]), _LOADING_PCS)
            colors = eplots.category_color_map(categories)
            # Clamped to the PCs the Select lists, and returned as "pc" so the Select shows the PC drawn.
            pc = min(max(int(pc or 1), 1), max(listed, 1))
            return {
                "loadings": eplots.build_loadings_figure(
                    components, features, categories, pc=pc, label_fn=_short_label, category_colors=colors
                ),
                "contribution": eplots.build_category_contribution_figure(
                    components, categories, category_colors=colors
                ),
                "pcs": [{"value": str(i), "label": f"PC{i}"} for i in range(1, listed + 1)],
                "pc": str(pc),
            }
        if tab == "features":
            return {"report": dict(meta.get("report") or {}), "n_features": len(meta.get("features_used") or [])}
        return {}

    # -- selection ----------------------------------------------------------
    def select(self, panel_id: str, rev: str | None, selected: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """The selection payload for a ``selectedData`` event on the map drawn as ``rev``."""
        view = self.view(panel_id, rev)
        rows = eplots.selection_to_rows(selected, view.slices if view else None)
        if view is None or rows.size == 0:
            with self._lock:
                self._selections.pop(str(panel_id), None)
            return None
        picked = view.frame.iloc[rows].reset_index(drop=True)
        with self._lock:
            self._selections[str(panel_id)] = picked
        return selection_payload(panel_id, view.unit, picked, view.key)

    def selection_frame(self, panel_id: str) -> pd.DataFrame | None:
        with self._lock:
            return self._selections.get(str(panel_id))

    def focus(self, panel_id: str, rev: str | None, click: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """The clicked point's keys, or None."""
        view = self.view(panel_id, rev)
        rows = eplots.selection_to_rows(click, view.slices if view else None)
        if view is None or rows.size == 0:
            return None
        return focus_payload(panel_id, view.frame.iloc[int(rows[0])].to_dict())

    def push_focus(self, focus: Mapping[str, Any] | None) -> str:
        """Send the clicked point to napari; returns the status line.

        A tracked point is focused by its track; an untracked one by its label
        (``object_id``), which napari centres on and selects in the segmentation layer.
        """
        push = self.wiring.push_to_napari
        if not focus or push is None:
            return "napari is not available in this viewer." if push is None else ""
        track = focus.get("track_id")
        timepoint = focus.get("timepoint")
        object_id = focus.get("object_id")
        by_label = {"object_id": int(object_id)} if track is None and object_id is not None else {}
        try:
            push(
                focus_scene(focus),
                [int(track)] if track is not None else [],
                timepoint=int(timepoint) if timepoint is not None else None,
                zoom=True,
                select_cell=True,
                **by_label,
            )
        except Exception as exc:
            logger.exception("Embedding panel: napari push failed")
            return f"napari: {type(exc).__name__}: {exc}"
        return f"Sent to napari: {focus_text(focus).removeprefix('Clicked: ')}"


def is_drawn_selection(selected: Any) -> bool:
    """True for a box or lasso the user drew (it carries ``range`` / ``lassoPoints``), or a deselect (``None``).

    When the map is redrawn (a filter greys points), plotly recomputes which points the kept
    selection holds and emits ``selectedData`` again without the drawn range, often with no
    points at all. That is not the user's selection and must neither replace nor clear it.
    """
    if selected is None:
        return True
    return isinstance(selected, Mapping) and bool(selected.get("range") or selected.get("lassoPoints"))


def selection_text(payload: Mapping[str, Any] | None) -> str:
    if not payload:
        return ""
    unit = str(payload.get("unit") or "object")
    text = f"{int(payload.get('n') or 0):,} {unit}s selected"
    tracks = payload.get("track_ids") or []
    if tracks and unit != "track":
        text += f" ({len(tracks):,} tracks)"
    scenes = payload.get("scenes") or []
    if len(scenes) > 1:
        text += f" in {len(scenes)} scenes"
    return text


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _store_options(store: Any) -> dict[str, Any]:
    """Option lists for the panel's selects, read from the store."""
    numeric = list(store.numeric_feature_columns()) if store is not None else []
    categorical = [c for c in store.categorical_columns() if c not in numeric] if store is not None else []
    present = {fsem.classify_column(c).family for c in numeric}
    families = [{"value": f, "label": f.capitalize()} for f in fsem.FAMILIES if f in fsem.MEASUREMENT_FAMILIES]
    families = [f for f in families if f["value"] in present] or [
        {"value": f, "label": f.capitalize()} for f in fsem.PROFILE_FAMILIES
    ]
    grouped = fsem.grouped_select_data(numeric)
    color = [{"group": "Categories", "items": [{"value": c, "label": c} for c in categorical]}] if categorical else []
    return {
        "numeric": numeric,
        "color": color + grouped,
        "custom": grouped,
        "families": families,
        "units": unit_options(store) if store is not None else [{"value": "object", "label": "Object"}],
    }


def _labelled(text: str, control: Any) -> Any:
    import dash_mantine_components as dmc

    return dmc.Stack([dmc.Text(text, size="xs", c="dimmed"), control], gap=2)


def embedding_panel_body(
    panel_id: str, config: Mapping[str, Any] | None = None, ctx: Any = None, *, header_extra: Sequence[Any] = ()
) -> Any:
    """The body of one embedding panel, restored from its saved ``config`` (the panel model's
    ``"embedding"`` entry). ``header_extra`` goes at the right of the header (the viewer's
    maximize control). ``ctx`` supplies the store the option lists come from."""
    import dash_mantine_components as dmc
    from dash import dcc, html

    wiring = wiring_from_ctx(ctx) if ctx is not None else None
    store = wiring.store if wiring is not None else None
    defaults = default_embedding_config(store) if store is not None and config is None else None
    s = normalize_settings(config, defaults)
    options = _store_options(store)
    valid_units = {o["value"] for o in options["units"]}
    if s["unit"] not in valid_units:
        s["unit"] = "object"
    methods = method_options()
    hints = [m["hint"] for m in methods if m["disabled"]]
    nd = "dv-no-drag"

    def pid(part: str) -> dict[str, Any]:
        return panel_id_for(part, panel_id)

    method_control = dmc.SegmentedControl(
        id=pid("method"),
        data=[{"value": m["value"], "label": m["label"], "disabled": m["disabled"]} for m in methods],
        value=s["method"],
        size="xs",
        className=nd,
    )
    header = dmc.Group(
        [
            dmc.Group(
                [
                    dmc.Text("Embedding", fw=600, size="sm"),
                    dmc.Tooltip(
                        html.Div(method_control, style={"display": "inline-block"}),
                        label=" · ".join(hints) or "Every method is available",
                        multiline=True,
                        w=320,
                        withinPortal=True,
                    ),
                    dmc.Button("Compute", id=pid("compute"), n_clicks=0, size="compact-xs", className=nd),
                    dmc.Button(
                        "Settings",
                        id=pid("gear"),
                        n_clicks=0,
                        size="compact-xs",
                        variant="subtle",
                        color="gray",
                        className=nd,
                    ),
                ],
                gap="xs",
            ),
            dmc.Group([dmc.Badge("", id=pid("badge"), variant="light", size="sm"), *header_extra], gap="xs"),
        ],
        justify="space-between",
        px="xs",
        wrap="nowrap",
    )
    status = dmc.Stack(
        [
            dmc.Progress(id=pid("progress"), value=0, size="xs", animated=False, striped=True),
            dmc.Text("", id=pid("status"), size="xs", c="dimmed"),
        ],
        gap=2,
        px="xs",
    )
    cap_default = emb.EMBEDDING_OBJECT_CAPS[s["method"]][0]
    settings = dmc.Collapse(
        dmc.Paper(
            dmc.SimpleGrid(
                [
                    _labelled(
                        "Features",
                        dmc.SegmentedControl(
                            id=pid("features"),
                            data=[
                                {"value": "all", "label": "All numeric"},
                                {"value": "families", "label": "Families"},
                                {"value": "custom", "label": "Custom"},
                            ],
                            value=s["features"],
                            size="xs",
                            className=nd,
                        ),
                    ),
                    html.Div(
                        _labelled(
                            "Feature families",
                            dmc.MultiSelect(
                                id=pid("families"),
                                data=options["families"],
                                value=s["families"],
                                size="xs",
                                className=nd,
                            ),
                        ),
                        id=pid("families-wrap"),
                        style={} if s["features"] == "families" else {"display": "none"},
                    ),
                    html.Div(
                        _labelled(
                            "Custom features",
                            dmc.MultiSelect(
                                id=pid("custom"),
                                data=options["custom"],
                                value=[c for c in s["custom"] if c in set(options["numeric"])],
                                searchable=True,
                                clearable=True,
                                limit=200,
                                maxDropdownHeight=320,
                                size="xs",
                                className=nd,
                            ),
                        ),
                        id=pid("custom-wrap"),
                        style={} if s["features"] == "custom" else {"display": "none"},
                    ),
                    _labelled(
                        "Scope",
                        dmc.SegmentedControl(
                            id=pid("scope"),
                            data=[
                                {"value": "all", "label": "All scenes"},
                                {"value": "current", "label": "Current scene"},
                            ],
                            value=s["scope"],
                            size="xs",
                            className=nd,
                        ),
                    ),
                    _labelled(
                        "Unit",
                        dmc.Select(id=pid("unit"), data=options["units"], value=s["unit"], size="xs", className=nd),
                    ),
                    _labelled(
                        "Max objects",
                        dmc.NumberInput(
                            id=pid("cap"),
                            value=s["max_objects"],
                            placeholder=f"auto ({cap_default:,})",
                            min=1,
                            step=1000,
                            allowDecimal=False,
                            debounce=600,
                            size="xs",
                            className=nd,
                        ),
                    ),
                    _labelled(
                        "Colour by",
                        dmc.Select(
                            id=pid("color"),
                            data=options["color"],
                            value=s["color"] if s["color"] in set(_option_values(options["color"])) else None,
                            placeholder="none",
                            searchable=True,
                            clearable=True,
                            limit=200,
                            maxDropdownHeight=320,
                            size="xs",
                            className=nd,
                        ),
                    ),
                    dmc.Stack(
                        [
                            dmc.Switch(
                                id=pid("hide"),
                                label="Hide filtered-out points",
                                checked=s["hide_filtered"],
                                size="xs",
                                className=nd,
                            ),
                            dmc.Switch(
                                id=pid("filtered"),
                                label="Embed filtered objects only",
                                checked=s["filtered_only"],
                                size="xs",
                                className=nd,
                            ),
                            dmc.Switch(
                                id=pid("balance"),
                                label="Balance feature categories",
                                checked=s["balance_categories"],
                                size="xs",
                                className=nd,
                            ),
                        ],
                        gap=6,
                    ),
                    html.Div(
                        dmc.Group(
                            [
                                _labelled(
                                    "Neighbours",
                                    dmc.NumberInput(
                                        id=pid("neighbors"),
                                        value=s["n_neighbors"],
                                        min=2,
                                        max=200,
                                        allowDecimal=False,
                                        debounce=600,
                                        size="xs",
                                        w=90,
                                        className=nd,
                                    ),
                                ),
                                _labelled(
                                    "Min dist",
                                    dmc.NumberInput(
                                        id=pid("mindist"),
                                        value=s["min_dist"],
                                        min=0,
                                        max=1,
                                        step=0.05,
                                        decimalScale=3,
                                        debounce=600,
                                        size="xs",
                                        w=90,
                                        className=nd,
                                    ),
                                ),
                            ],
                            gap="xs",
                        ),
                        id=pid("umap-wrap"),
                        style={} if s["method"] == "umap" else {"display": "none"},
                    ),
                    html.Div(
                        _labelled(
                            "Perplexity",
                            dmc.NumberInput(
                                id=pid("perplexity"),
                                value=s["perplexity"],
                                min=2,
                                max=100,
                                step=5,
                                debounce=600,
                                size="xs",
                                w=110,
                                className=nd,
                            ),
                        ),
                        id=pid("tsne-wrap"),
                        style={} if s["method"] == "tsne" else {"display": "none"},
                    ),
                    html.Div(
                        dmc.Switch(
                            id=pid("deterministic"),
                            label="Deterministic layout (slower)",
                            checked=s["deterministic"],
                            size="xs",
                            className=nd,
                        ),
                        id=pid("deterministic-wrap"),
                        style={} if s["method"] in ("umap", "pacmap") else {"display": "none"},
                    ),
                    dmc.Text(" · ".join(hints), size="xs", c="dimmed") if hints else html.Span(),
                ],
                cols=3,
                spacing="xs",
                verticalSpacing="xs",
            ),
            p="xs",
            withBorder=True,
        ),
        id=pid("settings"),
        opened=s["settings_open"],
    )

    graph_style = {"height": "100%", "width": "100%", "minHeight": 240}
    graph_config: Any = {"displaylogo": False, "responsive": True, "scrollZoom": True}
    map_panel = dmc.Stack(
        [
            html.Div(
                dcc.Graph(id=pid("graph"), style=graph_style, config=graph_config, className=nd),
                style={"flex": "1 1 auto", "minHeight": 0},
            ),
            dmc.Group(
                [
                    dmc.Text("", id=pid("selinfo"), size="xs"),
                    dmc.Button(
                        "Export selection CSV",
                        id=pid("export"),
                        n_clicks=0,
                        size="compact-xs",
                        variant="light",
                        className=nd,
                    ),
                    dmc.Button(
                        "Clear selection",
                        id=pid("clear"),
                        n_clicks=0,
                        size="compact-xs",
                        variant="subtle",
                        color="gray",
                        className=nd,
                    ),
                    dmc.Text("", id=pid("clicked-text"), size="xs", c="dimmed"),
                    dmc.Button(
                        "Show in napari",
                        id=pid("napari"),
                        n_clicks=0,
                        size="compact-xs",
                        variant="light",
                        disabled=True,
                        className=nd,
                    ),
                    dmc.Text("", id=pid("caption"), size="xs", c="dimmed"),
                ],
                gap="xs",
                px="xs",
            ),
        ],
        gap=2,
        style={"height": "100%"},
    )
    tab_panel_style = {"flex": "1 1 auto", "minHeight": 0, "overflow": "auto"}
    tabs = dmc.Tabs(
        [
            dmc.TabsList(
                [
                    dmc.TabsTab("Map", value="map"),
                    dmc.TabsTab("Variance", value="variance"),
                    dmc.TabsTab("Loadings", value="loadings"),
                    dmc.TabsTab("Features", value="features"),
                ],
                className=nd,
            ),
            dmc.TabsPanel(map_panel, value="map", style=tab_panel_style),
            dmc.TabsPanel(
                dmc.Stack(
                    [
                        dmc.Text("", id=pid("scree-caption"), size="xs", c="dimmed", px="xs"),
                        dcc.Graph(id=pid("scree"), style=graph_style, config=graph_config, className=nd),
                    ],
                    gap=2,
                    style={"height": "100%"},
                ),
                value="variance",
                style=tab_panel_style,
            ),
            dmc.TabsPanel(
                dmc.Stack(
                    [
                        dmc.Select(
                            id=pid("pc"),
                            data=[{"value": str(i), "label": f"PC{i}"} for i in range(1, _LOADING_PCS + 1)],
                            value=str(s["loadings_pc"]),
                            size="xs",
                            w=100,
                            px="xs",
                            className=nd,
                        ),
                        dmc.SimpleGrid(
                            [
                                dcc.Graph(id=pid("loadings"), style=graph_style, config=graph_config, className=nd),
                                dcc.Graph(id=pid("contribution"), style=graph_style, config=graph_config, className=nd),
                            ],
                            cols=2,
                            spacing="xs",
                            style={"flex": "1 1 auto", "minHeight": 0},
                        ),
                    ],
                    gap=2,
                    style={"height": "100%"},
                ),
                value="loadings",
                style=tab_panel_style,
            ),
            dmc.TabsPanel(html.Div(id=pid("report"), className=nd), value="features", style=tab_panel_style),
        ],
        id=pid("tabs"),
        value=s["tab"],
        # Inactive panels unmount. Kept mounted, the map's WebGL graph sat under display:none and,
        # shown again, never sent another box/lasso selection; remounted, a dcc.Graph does not plot
        # the figure it already holds, so the map is redrawn whenever its tab is opened.
        keepMounted=False,
        variant="outline",
        style={"flex": "1 1 auto", "minHeight": 0, "display": "flex", "flexDirection": "column"},
    )
    # The empty stores are created WITHOUT data: one created with data=None writes data back as it
    # mounts, which runs every callback taking it as an Input (an empty "selected" then published
    # None and cleared the object selection another embedding panel had made). They still read None.
    stores = [
        dcc.Store(id=pid("job")),
        dcc.Store(id=pid("result")),
        dcc.Store(id=pid("figrev")),
        dcc.Store(id=pid("selected")),
        dcc.Store(id=pid("clicked")),
        dcc.Store(id=pid("config"), data=s),
        # The app's filter inputs, copied in by register's clientside fan-out (INPUT_PART).
        dcc.Store(id=pid(INPUT_PART), data={}),
        dcc.Interval(id=pid("interval"), interval=POLL_MS, disabled=True, n_intervals=0),
        dcc.Download(id=pid("download")),
    ]
    return dmc.Stack([header, status, settings, tabs, *stores], gap=4, style={"height": "100%"})


def _option_values(data: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every value of grouped Select data (``[{"group", "items": [{"value", "label"}]}]``)."""
    return [str(i["value"]) for group in data for i in group.get("items", [])]


def features_report(report: Mapping[str, Any], n_features: int = 0) -> Any:
    """The Features tab: kept features by category, rows kept, and every dropped column by reason."""
    import dash_mantine_components as dmc
    from dash import html

    if not report:
        return dmc.Text("No feature report yet.", size="sm", c="dimmed", p="xs")
    total = int(report.get("rows_total") or 0)
    kept_rows = int(report.get("rows_kept") or 0)
    dropped_rows = int(report.get("rows_dropped") or 0)
    lines = [
        dmc.Text(
            f"{len(report.get('kept') or []) or n_features} features kept of {int(report.get('n_candidates') or 0)} "
            f"candidates; {kept_rows:,} of {total:,} rows embedded.",
            size="sm",
        )
    ]
    counts = report.get("category_counts") or {}
    if counts:
        colors = eplots.category_color_map(list(counts))
        lines.append(
            dmc.Group(
                [
                    dmc.Badge(
                        f"{cat} {n}", color="gray", variant="outline", size="sm", style={"borderColor": colors.get(cat)}
                    )
                    for cat, n in counts.items()
                ],
                gap=4,
            )
        )
    if dropped_rows and total:
        lines.append(
            dmc.Text(
                f"{dropped_rows:,} rows ({100.0 * dropped_rows / total:.1f}%) were left out for missing values.",
                size="xs",
            )
        )
    if int(report.get("rows_imputed") or 0):
        lines.append(
            dmc.Text(f"{int(report['rows_imputed']):,} rows had missing values filled with the median.", size="xs")
        )
    for block, n in (report.get("rows_missing_by_block") or {}).items():
        if total:
            lines.append(
                dmc.Text(
                    f"{int(n):,} rows ({100.0 * int(n) / total:.1f}%) have no {block} features.", size="xs", c="dimmed"
                )
            )
    partners = report.get("correlated_with") or {}
    for reason, columns in (report.get("dropped") or {}).items():
        columns = list(columns or [])
        if not columns:
            continue
        label = _DROP_REASONS.get(reason, reason.replace("_", " ").capitalize())
        items = [
            html.Li(f"{c} (~ {partners[c]})" if reason == "correlated" and c in partners else c) for c in columns[:500]
        ]
        if len(columns) > 500:
            items.append(html.Li(f"… and {len(columns) - 500} more"))
        lines.append(
            html.Details(
                [
                    html.Summary(f"{label}: {len(columns)}", style={"cursor": "pointer", "fontSize": 13}),
                    html.Ul(items, style={"fontSize": 12, "margin": "4px 0 4px 16px", "fontFamily": "monospace"}),
                ]
            )
        )
    return dmc.Stack(lines, gap=6, p="xs")


def components(ctx: Any = None) -> list[Any]:
    """Module-level components to add to the layout once: the selection and focus stores."""
    from dash import dcc

    return [dcc.Store(id=SELECTION_STORE), dcc.Store(id=FOCUS_STORE)]


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def warm_imports() -> None:
    """Import scikit-learn's PCA and plotly's figure classes ahead of the first map.

    A cold ``sklearn.decomposition`` import takes 1.5-4.5 s on Windows; paid inside the first
    job it was most of the plate's first PCA (5.8 s against 1.2 s warm).
    """
    import plotly.graph_objects  # noqa: F401
    import sklearn.decomposition  # noqa: F401


def _panel_of(callback_context: Any) -> str:
    """The ``panel`` of the MATCH output this callback run writes."""
    outputs = callback_context.outputs_list
    first = outputs[0] if isinstance(outputs, list) else outputs
    return str(first["id"]["panel"])


def register(app: Any, ctx: Any) -> None:
    """Register every embedding-panel callback on ``app`` (call once per app).

    The callback logic lives in an :class:`EmbeddingPanelRuntime`, kept on
    ``app._bfs_embedding_runtime`` for tests and for the assistant (its job manager).
    """
    from dash import ALL, MATCH, Input, Output, Patch, State, callback_context, dcc, no_update

    wiring = wiring_from_ctx(ctx)
    runtime = EmbeddingPanelRuntime(wiring)
    threading.Thread(target=warm_imports, name="bfs2-embedding-imports", daemon=True).start()
    filter_names = [name for name, _ in wiring.filter_inputs]
    filter_deps = [dep for _, dep in wiring.filter_inputs]

    def filters_of(panel_in: Any) -> list[Any] | None:
        """The filter values in a panel's input store, or ``None`` until the fan-out filled it."""
        panel_in = panel_in if isinstance(panel_in, Mapping) else {}
        if filter_deps and not panel_in.get("ready"):
            return None
        values = panel_in.get("values") or {}
        return [values.get(name) for name in filter_names]

    def spec_of(values: Sequence[Any]) -> FilterSpec:
        return wiring.spec(dict(zip(filter_names, values, strict=True)))

    def pid(part: str) -> dict[str, Any]:
        return panel_id_for(part, MATCH)

    # The app's filter inputs reach each panel through its own input store.
    if filter_deps:
        app.clientside_callback(
            named_input_fanout_js(filter_names),
            Output(panel_id_for(INPUT_PART, ALL), "data"),
            *filter_deps,
            State(panel_id_for(INPUT_PART, ALL), "id"),
            State(panel_id_for(INPUT_PART, ALL), "data"),
        )

    compute_inputs = [Input(pid(part), prop) for _, part, prop in _COMPUTE_CONTROLS]
    display_inputs = [Input(pid(part), prop) for _, part, prop in _DISPLAY_CONTROLS]
    n_compute = len(_COMPUTE_CONTROLS)

    def settings_of(values: Sequence[Any], controls: Sequence[tuple[str, str, str]], base: Any) -> dict[str, Any]:
        raw = dict(base) if isinstance(base, Mapping) else {}
        raw.update({key: value for (key, _, _), value in zip(controls, values, strict=True)})
        return normalize_settings(raw)

    @app.callback(
        output=[
            Output(pid("job"), "data"),
            Output(pid("result"), "data"),
            Output(pid("interval"), "disabled"),
        ],
        inputs=[*compute_inputs, Input(pid("compute"), "n_clicks"), Input(pid(INPUT_PART), "data")],
        state=[State(pid("job"), "data"), State(pid("result"), "data"), State(pid("config"), "data")],
    )
    def _submit(*args: Any) -> Any:
        filters = filters_of(args[n_compute + 1])
        if filters is None:  # the fan-out has not filled this panel's store yet
            return no_update, no_update, no_update
        panel = _panel_of(callback_context)
        settings = settings_of(args[:n_compute], _COMPUTE_CONTROLS, args[-1])
        current, result = args[-3], args[-2]
        triggered = callback_context.triggered_id
        force = isinstance(triggered, Mapping) and triggered.get("type") == f"{ID_PREFIX}-compute"
        job = runtime.submit(panel, settings, spec_of(filters), force=force, current=current)
        if job is None:
            return no_update, no_update, no_update
        status = runtime.poll(job)
        done = status.get("state") == "done"
        new_result = {"key": job["key"]} if done and (result or {}).get("key") != job["key"] else no_update
        return job, new_result, done or bool(job.get("pending")) or bool(job.get("error"))

    @app.callback(
        output=[
            Output(pid("status"), "children"),
            Output(pid("progress"), "value"),
            Output(pid("progress"), "animated"),
            Output(pid("progress"), "color"),
            Output(pid("result"), "data", allow_duplicate=True),
            Output(pid("interval"), "disabled", allow_duplicate=True),
        ],
        inputs=[Input(pid("interval"), "n_intervals"), Input(pid("job"), "data")],
        state=[State(pid("result"), "data")],
        prevent_initial_call=True,
    )
    def _poll(_n: Any, job: Any, result: Any) -> Any:
        status = runtime.poll(job)
        value, animated, color = status_progress(status)
        state = status.get("state")
        new_result: Any = no_update
        if state == "done" and job and (result or {}).get("key") != job.get("key"):
            new_result = {"key": job["key"]}
        return status_text(status), value, animated, color, new_result, state not in ("queued", "running")

    @app.callback(
        output=[
            Output(pid("graph"), "figure"),
            Output(pid("badge"), "children"),
            Output(pid("figrev"), "data"),
            Output(pid("caption"), "children"),
        ],
        inputs=[
            Input(pid("result"), "data"),
            Input(pid("color"), "value"),
            Input(pid("hide"), "checked"),
            Input(pid("tabs"), "value"),
            Input(pid(INPUT_PART), "data"),
        ],
        state=[State(pid("config"), "data")],
    )
    def _render(result: Any, color: Any, hide: Any, tab: Any, panel_in: Any, base: Any) -> Any:
        filters = filters_of(panel_in)
        if tab not in (None, "map") or filters is None:
            return no_update, no_update, no_update, no_update
        panel = _panel_of(callback_context)
        settings = normalize_settings({**(base or {}), "color": color, "hide_filtered": hide})
        try:
            rendered = runtime.render_map(panel, result, settings, spec_of(filters))
        except Exception as exc:
            logger.exception("Embedding panel: drawing the map failed")
            fig, _ = eplots.build_embedding_figure(
                pd.DataFrame({"x": [], "y": []}), empty_message=f"Could not draw the map: {exc}"
            )
            return fig, "", None, ""
        return rendered.figure, rendered.badge, rendered.rev, rendered.caption

    @app.callback(
        output=[
            Output(pid("scree"), "figure"),
            Output(pid("scree-caption"), "children"),
            Output(pid("loadings"), "figure"),
            Output(pid("contribution"), "figure"),
            Output(pid("pc"), "data"),
            Output(pid("report"), "children"),
            # The PC drawn, when a result with fewer PCs clamped the chosen one (a value the new
            # options do not list left the Select blank beside the clamped chart).
            Output(pid("pc"), "value"),
        ],
        inputs=[Input(pid("result"), "data"), Input(pid("tabs"), "value"), Input(pid("pc"), "value")],
    )
    def _tabs(result: Any, tab: Any, pc: Any) -> Any:
        content = runtime.tab_content(result, str(tab or "map"), int(pc or 1))
        out: list[Any] = [no_update] * 7
        if "scree" in content:
            out[0], out[1] = content["scree"], content["caption"]
        if "loadings" in content:
            out[2], out[3], out[4] = content["loadings"], content["contribution"], content["pcs"]
            if content["pc"] != str(pc):
                out[6] = content["pc"]
        if "report" in content:
            out[5] = features_report(content["report"], content.get("n_features", 0))
        return out

    @app.callback(
        output=[
            Output(pid("selected"), "data"),
            Output(pid("selinfo"), "children"),
            Output(pid("graph"), "figure", allow_duplicate=True),
        ],
        inputs=[Input(pid("graph"), "selectedData"), Input(pid("clear"), "n_clicks")],
        state=[State(pid("figrev"), "data")],
        prevent_initial_call=True,
    )
    def _select(selected: Any, _clear: Any, rev: Any) -> Any:
        panel = _panel_of(callback_context)
        triggered = callback_context.triggered_id
        cleared = isinstance(triggered, Mapping) and triggered.get("type") == f"{ID_PREFIX}-clear"
        if not cleared and not is_drawn_selection(selected):
            return no_update, no_update, no_update
        if cleared:
            runtime.select(panel, None, None)
            # Remove the box/lasso outline too; left in place it also swallows clicks on the points inside it.
            # A new selectionrevision makes plotly drop the user's selection, which uirevision keeps.
            cleared = Patch()
            cleared["layout"]["selections"] = []
            cleared["layout"]["selectionrevision"] = uuid.uuid4().hex[:8]
            view = runtime.view(panel, rev)
            for trace in range(len(view.slices.bounds) if view else 0):
                cleared["data"][trace]["selectedpoints"] = None  # un-dim the points outside the old selection
            return None, "", cleared
        payload = runtime.select(panel, rev, selected)
        return payload, selection_text(payload), no_update

    @app.callback(
        Output(pid("download"), "data"),
        Input(pid("export"), "n_clicks"),
        prevent_initial_call=True,
    )
    def _export(n_clicks: Any) -> Any:
        frame = runtime.selection_frame(_panel_of(callback_context))
        if not n_clicks or frame is None or frame.empty:
            return no_update
        return dcc.send_data_frame(frame.to_csv, "embedding_selection.csv", index=False)

    @app.callback(
        output=[
            Output(pid("clicked"), "data"),
            Output(pid("clicked-text"), "children"),
            Output(pid("napari"), "disabled"),
        ],
        inputs=[Input(pid("graph"), "clickData")],
        state=[State(pid("figrev"), "data")],
        prevent_initial_call=True,
    )
    def _focus(click: Any, rev: Any) -> Any:
        focus = runtime.focus(_panel_of(callback_context), rev, click)
        if focus is None:
            return no_update, no_update, no_update
        return focus, focus_text(focus), wiring.push_to_napari is None

    @app.callback(
        Output(pid("clicked-text"), "children", allow_duplicate=True),
        Input(pid("napari"), "n_clicks"),
        State(pid("clicked"), "data"),
        prevent_initial_call=True,
    )
    def _napari(n_clicks: Any, focus: Any) -> Any:
        if not n_clicks:
            return no_update
        return runtime.push_focus(focus)

    @app.callback(
        output=[
            Output(pid("families-wrap"), "style"),
            Output(pid("custom-wrap"), "style"),
            Output(pid("umap-wrap"), "style"),
            Output(pid("tsne-wrap"), "style"),
            Output(pid("deterministic-wrap"), "style"),
            Output(pid("cap"), "placeholder"),
        ],
        inputs=[Input(pid("features"), "value"), Input(pid("method"), "value")],
    )
    def _visibility(features: Any, method: Any) -> Any:
        shown: dict[str, str] = {}
        hidden = {"display": "none"}
        method = method if method in emb.EMBEDDING_METHODS else "pca"
        return (
            shown if features == "families" else hidden,
            shown if features == "custom" else hidden,
            shown if method == "umap" else hidden,
            shown if method == "tsne" else hidden,
            shown if method in ("umap", "pacmap") else hidden,
            f"auto ({emb.EMBEDDING_OBJECT_CAPS[method][0]:,})",
        )

    @app.callback(
        Output(pid("settings"), "opened"),
        Input(pid("gear"), "n_clicks"),
        State(pid("settings"), "opened"),
        prevent_initial_call=True,
    )
    def _toggle_settings(n_clicks: Any, opened: Any) -> Any:
        return not opened if n_clicks else no_update

    @app.callback(
        Output(pid("config"), "data"),
        inputs=[*compute_inputs, *display_inputs],
        state=[State(pid("config"), "data")],
        prevent_initial_call=True,
    )
    def _persist(*args: Any) -> Any:
        values = args[:-1]
        settings = settings_of(values, (*_COMPUTE_CONTROLS, *_DISPLAY_CONTROLS), args[-1])
        return no_update if settings == normalize_settings(args[-1]) else settings

    @app.callback(
        Output(SELECTION_STORE, "data"),
        Input(panel_id_for("selected", ALL), "data"),
        State(SELECTION_STORE, "data"),
        prevent_initial_call=True,
    )
    def _publish_selection(values: Any, published: Any) -> Any:
        value = _triggered_value(callback_context, values)
        # A panel's Clear (or deselect) withdraws only the selection that panel published:
        # it must not clear one another panel drew since.
        triggered = callback_context.triggered_id
        owner = published.get("panel") if isinstance(published, Mapping) else None
        if value is None and owner is not None and isinstance(triggered, Mapping):
            return no_update if str(triggered.get("panel")) != str(owner) else None
        return value

    @app.callback(
        Output(FOCUS_STORE, "data"),
        Input(panel_id_for("clicked", ALL), "data"),
        prevent_initial_call=True,
    )
    def _publish_focus(values: Any) -> Any:
        return _triggered_value(callback_context, values)

    app._bfs_embedding_runtime = runtime


def _triggered_value(callback_context: Any, values: Sequence[Any]) -> Any:
    """The value of the ALL-input entry that triggered this run (no_update when none did)."""
    from dash import no_update

    triggered = callback_context.triggered_id
    if not isinstance(triggered, Mapping):
        return no_update
    ids = [entry.get("id") for entry in callback_context.inputs_list[0]]
    for cid, value in zip(ids, values or [], strict=False):
        if cid == dict(triggered):
            return value
    return no_update
