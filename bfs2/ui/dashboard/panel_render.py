"""Per-panel rendering helpers for the Data Viewer's extra panels (pure; no Dash import).

The extra (palette-added) panels used to be drawn by ONE callback with an ``ALL``
output, so any change — a filter, a scene, adding a panel, editing one panel's
axes — rebuilt and resent every panel's figure. On a 645k-object lattice project
adding the 12th panel took ~45 s. The panels now render one request per panel
(a ``MATCH`` callback keyed by panel id); this module holds the pure pieces that
make that work and that tests can exercise without a running server:

* :func:`panel_render_key` — a stable key for "what this panel would draw", so a
  panel whose inputs did not change answers ``no_update`` instead of resending.
* :class:`PanelFigureCache` — a small thread-safe LRU of built figures, keyed by
  that render key and invalidated when the backing store object is swapped.
* :func:`plan_grid_patch` — turns a panel-model change into ``Patch`` operations on
  the grid's ``items`` (append / delete / replace one item) so unchanged panels
  keep their mounted graphs and figures.
* :func:`sync_panel_classifiers` — folds the per-panel "Color by classifier"
  widgets into the panel model, so a panel's whole config travels in one place.
* The clientside JavaScript that packs the shared display state (axes, colour,
  units, 3D overlay; the filters travel separately in ``dv-filter-state``, see
  :mod:`bfs2.ui.dashboard.filter_state`) into one store, fans the panel model out
  to each panel's own config store, and copies both states into each panel's own
  input store (:data:`PANEL_INPUT_TYPE`), so a panel render takes no global Input.
* :func:`resolve_panel_axes` — the render-time axis rules of the view mode.
* :func:`drop_missing_columns` / :func:`add_dropped_notice` — a panel's axes on a
  column the store no longer has fall back, with a note in the figure; the render
  reports the columns in the panel's :data:`PANEL_DROPPED_TYPE` store, and
  ``panels.clear_dropped_columns`` then clears them from the panel's own config.
"""

from __future__ import annotations

import hashlib
import json
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from bfs2.analytics.track_plots import CHART_TYPES
from bfs2.ui.dashboard.context import NONE_OPTION
from bfs2.ui.dashboard.modes import TIME_COLUMN, AxisContext, resolve_axes

# Figures kept per process. Each entry is one panel's figure for one exact input
# state; a dozen panels toggled between two or three filter states fit, while the
# memory held by large point clouds stays bounded.
PANEL_FIGURE_CACHE_SIZE = 24

# _panel_figure arguments a LINEAGE panel actually reads. Every other argument
# (axes, colour, filters, binning, 3D overlay) leaves its dendrogram unchanged.
_LINEAGE_ARGS = ("scene", "track_ids", "interval_min", "x_time_unit", "lineage_view", "lineage_click")
# Arguments only a lineage panel reads, and only a scatter3d panel reads.
_LINEAGE_ONLY_ARGS = ("lineage_view", "lineage_click")
_SCATTER3D_ONLY_ARGS = ("show_unselected", "unselected_opacity")

# Each panel's own input store, ``{"type": PANEL_INPUT_TYPE, "panel": id}``: the
# filter state plus the display state that panel kind reads, copied in by one
# clientside fan-out (PANEL_INPUT_FANOUT_JS). The per-panel render callbacks (graph
# and table) take ONLY per-panel Inputs, never a global id.
#
# Why: a mode switch or a preset load writes the panel model AND the rail controls
# in one response, so the grid callback (which removes the old panels) and every
# mounted panel's render are requested together. Dash 4.5 lets at most 12 HTTP
# callbacks run at once and queues the rest; a render still queued when the grid's
# answer removed its panel was dispatched anyway, and because its global Inputs
# (dv-filter-state, dv-panel-shared) still existed beside the missing MATCH ones the
# renderer raised "ReferenceError: A nonexistent object was used in an `Input` ...
# dv-panel-cfg MATCH [panel-10]" (2 of 2 lattice runs, 3 of 3 proj_dmc3 runs with 11
# extra panels). When EVERY Input of a callback is missing, the renderer skips it
# instead (dash-renderer ``fillVals(..., allowAllMissing=true)`` returns null), so a
# render whose Inputs are all per-panel is dropped once its panel is gone, whenever
# it was queued. (A State on the grid's output does not order anything: Dash holds a
# requested callback only for pending Inputs.)
PANEL_INPUT_TYPE = "dv-panel-in"


def panel_input_seed(kind: str) -> dict[str, Any]:
    """Initial data of a panel's input store: its kind, ``"graph"`` or ``"table"`` (pure).

    The fan-out fills in the state; until it has, the render callback sees no
    ``filter`` and draws nothing.
    """
    return {"kind": kind}


def panel_render_key(ptype: str, args: Mapping[str, Any], extra: Sequence[Any] = ()) -> str:
    """Return a stable key for the figure an extra panel would draw (pure).

    ``args`` are the resolved keyword arguments of the panel figure builder (the
    panel's own axes/colour/binning merged with the shared filter state), and
    ``extra`` carries the store revision tokens. Arguments a panel type never
    reads are dropped first, so e.g. toggling the 3D grey overlay re-renders only
    scatter3d panels and an X-axis change leaves lineage panels alone. Equal
    inputs always give equal keys; values without a JSON form (the ``FilterSpec``
    dataclass) are keyed by their ``repr``, which differs whenever they differ.
    """
    if ptype == "lineage":
        kept = {k: args.get(k) for k in _LINEAGE_ARGS}
    else:
        drop = set(_LINEAGE_ONLY_ARGS)
        if ptype != "scatter3d":
            drop.update(_SCATTER3D_ONLY_ARGS)
        elif not args.get("show_unselected"):
            drop.add("unselected_opacity")
        kept = {k: v for k, v in args.items() if k not in drop}
    payload = json.dumps([ptype, kept, list(extra)], sort_keys=True, default=repr, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def resolve_panel_axes(ptype: str, args: Mapping[str, Any], actx: AxisContext) -> dict[str, Any]:
    """``args`` with the X / Color / Facet that suit ``ptype`` in the view mode (pure).

    The extra-panel counterpart of the main chart's render-time
    :func:`~bfs2.ui.dashboard.modes.resolve_axes`: whatever the rail, a right-click
    override or a loaded preset left, a panel draws only axes valid for its type (a
    plate bar never gets a continuous X, a line always runs over time). A lineage
    panel has no axes and is returned unchanged.
    """
    if ptype not in CHART_TYPES:
        return dict(args)
    axes = resolve_axes(ptype, args.get("x"), args.get("color_by"), args.get("facet_by"), actx)
    return {**args, "x": axes.x, "color_by": axes.color_by, "facet_by": axes.facet_by}


# The values an axis picker holds for "no column".
_NO_COLUMN = (None, "", NONE_OPTION)
# The name of the figure annotation add_dropped_notice writes.
DROPPED_NOTICE_NAME = "dropped-columns"
# Each graph panel's report of the columns its figure noted, ``{"type":
# PANEL_DROPPED_TYPE, "panel": id}``: written with the note and emptied by the next render
# that leaves nothing out. Read as State only (by the render, and by the callback that
# clears those names from the panel's own config on the next view change).
PANEL_DROPPED_TYPE = "dv-panel-dropped"


def _columns_of(value: Any) -> list:
    """A Y value as a list of columns (a lone name is a list of one)."""
    return [value] if isinstance(value, str) else list(value or [])


def drop_missing_columns(
    args: Mapping[str, Any], columns: Iterable[str], fallback: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """``args`` without an X / Y / Color / Facet the store does not have, and the columns left out (pure).

    A store rebuild (a plate-map save, a compared classifier run dropped) or a view
    saved on other data can leave a panel's own config naming a column the store no
    longer has, and every query on it raised "Invalid column name(s)" (an HTTP 500 per
    render). Like the rail's stale picks, each falls back: X, Color and Facet to
    ``fallback``'s value (the rail's) when the store has it, else X to ``timepoint``
    and Color and Facet to none; Y keeps the features it still has, else takes the
    fallback's. The chart type's axis rules then pick the axes it suits. ``args``
    comes back unchanged when every column holds.
    """
    have = {str(c) for c in columns}
    fallback = fallback or {}
    out = dict(args)
    dropped: list[str] = []
    for key in ("x", "color_by", "facet_by"):
        value = out.get(key)
        if value in _NO_COLUMN or str(value) in have:
            continue
        dropped.append(str(value))
        alt = fallback.get(key)
        if alt not in _NO_COLUMN and str(alt) in have:
            out[key] = alt
        else:
            out[key] = TIME_COLUMN if key == "x" and TIME_COLUMN in have else None
    ys = _columns_of(out.get("y"))
    kept = [c for c in ys if str(c) in have]
    if len(kept) != len(ys):
        dropped.extend(str(c) for c in ys if str(c) not in have)
        out["y"] = kept or [c for c in _columns_of(fallback.get("y")) if str(c) in have]
    return out, tuple(dict.fromkeys(dropped))


def add_dropped_notice(fig: Any, dropped: Sequence[str]) -> Any:
    """``fig`` with a note naming the columns :func:`drop_missing_columns` left out; unchanged for none."""
    if dropped:
        fig.add_annotation(
            name=DROPPED_NOTICE_NAME,
            text=f"Not in the data any more: {', '.join(dropped)}",
            xref="paper",
            yref="paper",
            x=0.01,
            y=0.99,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            font={"size": 11, "color": "#ffa94d"},
            bgcolor="rgba(15,17,23,0.75)",
            bordercolor="#e8590c",
            borderwidth=1,
        )
    return fig


class PanelFigureCache:
    """A small thread-safe LRU of panel figures, scoped to one backing store object.

    Dash serves callbacks from several threads, so every access takes a lock. The
    cache remembers WHICH store object its entries were built from (weakly, so a
    closed store can be collected); when the dashboard swaps in a rebuilt store
    (a reload, or a classifier change) the entries are dropped and the
    :meth:`generation` counter moves on, which callers fold into their render keys
    so every panel redraws from the new data.
    """

    def __init__(self, maxsize: int = PANEL_FIGURE_CACHE_SIZE) -> None:
        self.maxsize = max(1, int(maxsize))
        self._entries: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._owner: Callable[[], Any] | None = None
        self._generation = 0

    def generation(self, owner: Any) -> int:
        """Bind the cache to ``owner`` (the backing store) and return its generation.

        A different ``owner`` than last time clears the entries and bumps the
        generation, so figures built from a replaced store are never served.
        """
        with self._lock:
            current = self._owner() if self._owner is not None else None
            if current is not owner:
                self._entries.clear()
                self._generation += 1
                try:
                    self._owner = weakref.ref(owner)
                except TypeError:  # an object without weakref support: hold it strongly
                    self._owner = lambda: owner
            return self._generation

    def get(self, key: str) -> Any | None:
        """Return the cached figure for ``key`` (marking it most recent), or ``None``."""
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key``, evicting the least recently used entries."""
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def store_generation(cache: PanelFigureCache, store: Any) -> int:
    """``cache``'s generation for the store the dashboard reads now.

    The launcher's ``_StoreProxy`` holds the live store in ``_store`` and swaps it
    on a reload or a classifier rebuild, so the proxy itself never changes; the
    inner store is what identifies the data. A plain store is its own identity.
    """
    try:
        inner = object.__getattribute__(store, "_store")
    except AttributeError:
        inner = store
    return cache.generation(inner)


@dataclass(frozen=True)
class GridPatchPlan:
    """Item operations that turn the mounted grid items into a new panel set.

    Applied in this order: delete ``deletes`` (indices into the MOUNTED items,
    descending so earlier deletions do not shift later ones), replace the items at
    ``replaces`` (indices into ``panels``, which then equal the surviving item
    positions), then append ``panels[i]`` for each ``i`` in ``appends``.
    """

    deletes: tuple[int, ...] = ()
    replaces: tuple[int, ...] = ()
    appends: tuple[int, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.deletes or self.replaces or self.appends)


def grid_item_signature(panel: Mapping[str, Any], primary_ids: Sequence[str] = ()) -> str:
    """What a panel's grid ITEM is built from, beyond its id (pure).

    An extra panel's body depends on its plot type (a graph or a table, its header
    text, the lineage graph's fixed size), so a type change needs a new item. The
    two primary panels render the same body whatever their model type says. An
    embedding panel's body is built from its settings (its ``"embedding"`` entry,
    which only a loaded view sets), so new settings need a new item too.
    """
    if str(panel.get("id")) in primary_ids:
        return "primary"
    ptype = str(panel.get("type", "line"))
    settings = panel.get("embedding")
    if ptype == "embedding" and isinstance(settings, Mapping):
        digest = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        return f"{ptype}#{digest[:12]}"
    return ptype


def grid_item_types(panels: Sequence[Mapping[str, Any]] | None, primary_ids: Sequence[str] = ()) -> dict[str, str]:
    """Map each panel id to its :func:`grid_item_signature` (pure)."""
    return {str(p["id"]): grid_item_signature(p, primary_ids) for p in panels or [] if p.get("id")}


def plan_grid_patch(
    mounted_ids: Sequence[str] | None,
    mounted_types: Mapping[str, str] | None,
    panels: Sequence[Mapping[str, Any]],
    live_classifiers: Mapping[str, Any] | None = None,
    primary_ids: Sequence[str] = (),
    classifier_default: str | None = None,
) -> GridPatchPlan | None:
    """Plan the smallest ``items`` change that turns the mounted grid into ``panels`` (pure).

    ``mounted_ids`` / ``mounted_types`` describe the items the grid holds now (in
    item order) and ``panels`` is the new model. Panels whose id and item
    signature are unchanged are KEPT, so their mounted graphs keep their figures;
    removed ids are deleted, new ids appended, and an item whose signature changed
    (a new plot type), or whose classifier widget no longer shows the model's
    classifier (a loaded view), is rebuilt in place. Returns ``None`` when the
    change cannot be expressed that way — no record of the mounted items,
    duplicate or missing ids, or a reorder of kept panels — and the caller then
    rebuilds every item, exactly as before. ``classifier_default`` is the widget
    value meaning "no classifier override" (a model entry without a classifier
    shows it).
    """
    if mounted_ids is None or mounted_types is None:
        return None
    if any(not p.get("id") for p in panels):
        return None
    mounted = [str(i) for i in mounted_ids]
    new_ids = [str(p["id"]) for p in panels]
    if len(set(mounted)) != len(mounted) or len(set(new_ids)) != len(new_ids):
        return None
    if any(m not in mounted_types for m in mounted):
        return None
    wanted = set(new_ids)
    kept = [m for m in mounted if m in wanted]
    if kept != new_ids[: len(kept)]:
        return None
    live = live_classifiers or {}
    deletes = tuple(i for i in range(len(mounted) - 1, -1, -1) if mounted[i] not in wanted)
    replaces: list[int] = []
    for i, pid in enumerate(kept):
        panel = panels[i]
        if mounted_types[pid] != grid_item_signature(panel, primary_ids):
            replaces.append(i)
        elif pid in live and (panel.get("classifier") or classifier_default) != (live[pid] or classifier_default):
            replaces.append(i)
    appends = tuple(range(len(kept), len(new_ids)))
    return GridPatchPlan(deletes=deletes, replaces=tuple(replaces), appends=appends)


def sync_panel_classifiers(
    panels: Sequence[Mapping[str, Any]] | None,
    classifier_ids: Sequence[Mapping[str, Any]] | None,
    classifier_values: Sequence[Any] | None,
    classifier_default: str | None = None,
) -> list[dict] | None:
    """Fold the per-panel "Color by classifier" widget values into the panel model (pure).

    Returns the new panel list when any panel's model ``classifier`` differs from
    its widget, else ``None`` (nothing to write). A panel without a ``classifier``
    key counts as ``classifier_default``, so a freshly mounted widget showing the
    default is not an edit. Keeping the model in step with the widgets lets each panel's
    config store carry everything its figure depends on.
    """
    live = {str(cid.get("panel")): val for cid, val in zip(classifier_ids or [], classifier_values or [], strict=False)}
    changed = False
    out: list[dict] = []
    for panel in panels or []:
        entry = dict(panel)
        pid = str(entry.get("id"))
        if pid in live:
            value = live[pid] or classifier_default
            if (entry.get("classifier") or classifier_default) != value:
                entry["classifier"] = value
                changed = True
        out.append(entry)
    return out if changed else None


def pack_state_js(keys: Sequence[str]) -> str:
    """Clientside function packing its positional arguments into ``{key: value}`` (pure).

    The shared display state every extra panel reads (``dv-panel-shared``) is one
    store written by this function, with the callback's Inputs/States in the
    order of ``keys`` followed by ONE more State: the store's own current value.
    Missing values become ``null`` so the server sees the same ``None`` it did
    before. When the packed state equals the current one it returns
    ``no_update``: Dash re-fires a callback whenever an Input component is
    re-mounted or carried over by a grid patch (``dv-lineage-view`` lives inside
    the grid), and an unchanged state must not fan out to every panel.
    """
    return (
        "function() {\n"
        f"    var keys = {json.dumps(list(keys))};\n"
        "    var out = {};\n"
        "    for (var i = 0; i < keys.length; i++) {\n"
        "        out[keys[i]] = arguments[i] === undefined ? null : arguments[i];\n"
        "    }\n"
        "    var current = arguments[keys.length];\n"
        "    return JSON.stringify(out) === JSON.stringify(current) ? window.dash_clientside.no_update : out;\n"
        "}"
    )


# Clientside: copy each extra panel's model entry into ITS config store, leaving
# every unchanged panel alone (per-element no_update), so editing one panel's
# config re-renders that panel only. A changed plot TYPE is skipped too: the grid
# replaces that panel's item (a new body, seeded with the new entry), so writing
# the old item's store would only render a figure that is about to be discarded.
# Entries are compared key-order-insensitively (a re-normalized entry is the same
# config, just with its keys in another order).
_CANON_JS = """
    var canon = function(v) {
        if (Array.isArray(v)) { return '[' + v.map(canon).join(',') + ']'; }
        if (v && typeof v === 'object') {
            return '{' + Object.keys(v).sort().map(function(k) { return JSON.stringify(k) + ':' + canon(v[k]); }).join(',') + '}';
        }
        return JSON.stringify(v === undefined ? null : v);
    };
"""

PANEL_CFG_FANOUT_JS = (
    """
function(panels, ids, current) {
    var nu = window.dash_clientside.no_update;
"""
    + _CANON_JS
    + """
    var ptype = function(p) { return String(p && p.type !== undefined ? p.type : 'line'); };
    var byId = {};
    (panels || []).forEach(function(p) { if (p && p.id) { byId[String(p.id)] = p; } });
    return (ids || []).map(function(cid, i) {
        var entry = byId[String(cid.panel)];
        var cur = (current || [])[i];
        if (entry === undefined || (cur && ptype(entry) !== ptype(cur))) { return nu; }
        return canon(entry) === canon(cur) ? nu : entry;
    });
}
"""
)

# Clientside: copy the filter state and the display state each panel kind reads into
# every mounted panel's input store (PANEL_INPUT_TYPE), leaving unchanged ones alone
# (per-element no_update), so one filter change renders each panel exactly once. A
# table reads only the filters, Y and the store revision, so an X or colour change
# sends it no request. Nothing is written until both states exist.
PANEL_INPUT_FANOUT_JS = (
    """
function(filter, shared, ids, current) {
    var nu = window.dash_clientside.no_update;
"""
    + _CANON_JS
    + """
    if (filter === null || filter === undefined || shared === null || shared === undefined) {
        return (ids || []).map(function() { return nu; });
    }
    var orNull = function(v) { return v === undefined ? null : v; };
    return (ids || []).map(function(cid, i) {
        var cur = (current || [])[i] || {};
        var kind = cur.kind || 'graph';
        var next = kind === 'table'
            ? {kind: kind, filter: filter, y: orNull(shared.y), store_rev: orNull(shared.store_rev)}
            : {kind: kind, filter: filter, shared: shared};
        return canon(next) === canon(cur) ? nu : next;
    });
}
"""
)


def named_input_fanout_js(names: Sequence[str]) -> str:
    """Clientside fan-out of named global values into each mounted panel's own input store (pure).

    For a panel type that renders itself (a plate map, an embedding) and so is not
    filled by :data:`PANEL_INPUT_FANOUT_JS`. The callback takes the values as Inputs in
    ``names`` order, then its stores' ids and data as States, and writes
    ``{"ready": true, "values": {name: value}}`` to each store whose content differs
    (per-element no_update otherwise). Its render then takes the store, a per-panel
    Input, instead of the global ones (see :data:`PANEL_INPUT_TYPE` for why).
    """
    return (
        "function() {\n"
        f"    var names = {json.dumps(list(names))};\n"
        "    var args = Array.prototype.slice.call(arguments);\n"
        "    var ids = args[names.length] || [];\n"
        "    var current = args[names.length + 1] || [];\n"
        "    var nu = window.dash_clientside.no_update;\n" + _CANON_JS + "    var values = {};\n"
        "    names.forEach(function(name, i) { values[name] = args[i] === undefined ? null : args[i]; });\n"
        "    var next = {ready: true, values: values};\n"
        "    return ids.map(function(_id, i) { return canon(next) === canon(current[i] || {}) ? nu : next; });\n"
        "}"
    )


def primary_panels_js(primary_id: str) -> str:
    """Clientside: the primary chart's own model entry, or no_update when it is unchanged (pure).

    The primary chart reads only its own entry (axes, binning, type and its "Color
    by classifier" choice), so it must not re-render when an extra panel is added,
    removed or edited.
    """
    return (
        "function(panels, current) {\n" + _CANON_JS + f"    var pid = {json.dumps(str(primary_id))};\n"
        "    var out = (panels || []).filter(function(p) { return p && String(p.id) === pid; });\n"
        "    return canon(out) === canon(current) ? window.dash_clientside.no_update : out;\n"
        "}"
    )


def primary_panels(panels: Sequence[Mapping[str, Any]] | None, primary_id: str) -> list[dict]:
    """Python mirror of :func:`primary_panels_js` for the store's initial value (pure)."""
    return [dict(panel) for panel in panels or [] if str(panel.get("id")) == str(primary_id)]
