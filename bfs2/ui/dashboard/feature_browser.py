"""Feature browser: a searchable, grouped picker over a project's feature columns.

A plate table carries ~640 numeric features (360 of them ``cp_Zernike_*``) whose names
run to ~75 characters, which a flat Select cannot make findable. This picker groups
them compartment > channel > family (> sub-family for a large family, e.g. Zernike),
labels each with the short name from :mod:`bfs2.analytics.feature_semantics` (the
shared preprocessing-chain suffix is never shown; the full column name is the
tooltip), and searches every token server-side: ``nuc mean C1`` finds the GPU and CP
mean intensities of the C1 nuclei.

One factory, :func:`feature_browser`, builds an instance under an id prefix (``pid``).
The same callbacks serve every instance, so the numeric-filter "add", the X/Y
"Browse..." buttons and the embedding feature selection are all instances:

- ``{"type": "dvfb-value", "pid": pid}`` ``data`` holds the selection (a column, or a
  list of columns when ``multi=True``);
- ``{"type": "dvfb-picked", "pid": pid}`` ``data`` is ``{"column", "n"}``, a new value
  on every pick even of the same column, for consumers that act on a pick (add a
  filter row) rather than hold a selection.

Keyboard: the search box has focus when the picker opens; typing filters,
ArrowUp/ArrowDown move the highlight and Enter picks it (Escape closes). Starred
features and the recent picks are remembered per instance in the browser's
``localStorage``.

The rest of the app is reached through :func:`wiring_from_ctx` only.
"""

from __future__ import annotations

import functools
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from bfs2.analytics.feature_semantics import (
    FAMILIES,
    MEASUREMENT_FAMILIES,
    ColumnInfo,
    classify_column,
    grouped_select_data,
    measurement_columns,
    plottable_columns,
    search_features,
)

__all__ = [
    "DEFAULT_MAX_ITEMS",
    "SCOPES",
    "SOURCES",
    "BrowseView",
    "BrowserIndex",
    "BrowserWiring",
    "FeatureEntry",
    "attrs",
    "browse_view",
    "build_index",
    "components",
    "count_text",
    "display_labels",
    "fb_id",
    "feature_browser",
    "first_pick",
    "icon",
    "picked_event",
    "register",
    "toggle_favourite",
    "toggle_multi",
    "trigger_text",
    "update_recent",
    "wiring_from_ctx",
]

# Column sets an instance can browse (resolved against the store at callback time).
SOURCES = ("numeric", "profile", "measurement", "all")
# Listing scopes: every feature, the starred ones, the recently picked ones.
SCOPES = ("all", "fav", "recent")
DEFAULT_MAX_ITEMS = 120
RECENT_LIMIT = 12
# A family with more members than this is split into sub-families by measurement name
# ("Zernike 3 1 XY" -> "Zernike"); a sub-family needs at least _SUBGROUP_MIN_MEMBERS.
_SUBGROUP_MIN_LEAF = 40
_SUBGROUP_MIN_MEMBERS = 4
_GENERAL = "General"
_AXIS_TOKEN = re.compile(r"^(?:\d+|[XYZ]{1,2}|C\d+)$")
_COMPARTMENT_RANK = {"nuclei": 0, "nucleus": 0, "cell": 1, "cells": 1, "cytoplasm": 2, "cyto": 2}
_FAMILY_TITLES = {f: ("Identifiers" if f == "id" else f.capitalize()) for f in FAMILIES}
_EMPTY_MEMORY: dict[str, list[str]] = {"fav": [], "recent": []}
_STORAGE_PREFIX = "bfs.dv.featureBrowser."
_REGISTERED_ATTR = "_bfs_feature_browser_registered"
_TARGETS_ATTR = "_bfs_feature_browser_targets"


# --------------------------------------------------------------------------- adapter


@dataclass(frozen=True)
class BrowserWiring:
    """What the browser needs from the app: column sets and optional pick targets.

    ``columns(source)`` returns the columns for a :data:`SOURCES` name.
    ``browse_targets`` maps an instance ``pid`` to the Dash ``Output`` its picks write.
    """

    columns: Callable[[str], list[str]]
    browse_targets: tuple[tuple[str, Any], ...] = ()


def wiring_from_ctx(ctx: Any) -> BrowserWiring:
    """The one place this module reads the app context (duck-typed).

    Reads ``ctx.store`` (a ``TrackDataStore`` or the viewer's store proxy): its
    ``numeric_feature_columns()`` and ``all_columns()``. Optional
    ``ctx.browse_targets``: ``{pid: dash.Output}``; :func:`register` writes each
    instance's picked column to that Output (``allow_duplicate`` is added), and
    :func:`components` returns one "Browse..." button per entry, in order. A target
    given as ``(dash.Output, "append")`` adds the pick to the list the Output's
    property holds (a multi-select), instead of replacing it.
    """
    store = getattr(ctx, "store", None)

    def columns(source: str) -> list[str]:
        if store is None:
            return []
        raw = store.all_columns() if source == "all" else store.numeric_feature_columns()
        if source == "profile":
            raw = measurement_columns(raw)
        elif source == "measurement":
            raw = measurement_columns(raw, MEASUREMENT_FAMILIES)
        return plottable_columns(raw)

    targets = tuple((str(pid), out) for pid, out in dict(getattr(ctx, "browse_targets", None) or {}).items())
    return BrowserWiring(columns=columns, browse_targets=targets)


# --------------------------------------------------------------------------- ids


def fb_id(kind: str, pid: Any, **extra: Any) -> dict[str, Any]:
    """Pattern-matching id of one browser part: ``{"type": "dvfb-<kind>", "pid": pid, ...}``."""
    return {"type": f"dvfb-{kind}", "pid": pid, **extra}


# --------------------------------------------------------------------------- index (pure)


@dataclass(frozen=True)
class FeatureEntry:
    """One browsable column: its display labels and its place in the group tree."""

    column: str
    label: str
    leaf_label: str
    path: tuple[str, ...]


@dataclass
class _Node:
    count: int = 0
    children: dict[str, _Node] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BrowserIndex:
    """Every entry of a column set, by column, and the group tree over them."""

    entries: tuple[FeatureEntry, ...]
    by_column: Mapping[str, FeatureEntry]
    tree: _Node

    def node(self, path: Sequence[str]) -> _Node | None:
        node = self.tree
        for name in path:
            child = node.children.get(name)
            if child is None:
                return None
            node = child
        return node

    def columns_under(self, path: Sequence[str]) -> list[str]:
        prefix = tuple(path)
        return [e.column for e in self.entries if e.path[: len(prefix)] == prefix]


def _top_group(info: ColumnInfo) -> str:
    if info.compartment:
        return info.compartment[:1].upper() + info.compartment[1:]
    return _FAMILY_TITLES[info.family]


def _base_path(info: ColumnInfo) -> tuple[str, ...]:
    if info.compartment:
        return (_top_group(info), info.channel or "All channels", _FAMILY_TITLES[info.family])
    return (_top_group(info),)


def _subfamily(measurement: str) -> str:
    """The measurement's name before its first index/axis token (``Zernike 3 1 XY`` -> ``Zernike``)."""
    words: list[str] = []
    for word in measurement.split():
        if _AXIS_TOKEN.match(word):
            break
        words.append(word)
    return " ".join(words) or measurement


def _path_rank(name: str) -> tuple[int, Any]:
    low = name.lower()
    if low in _COMPARTMENT_RANK:
        return (0, _COMPARTMENT_RANK[low])
    match = re.fullmatch(r"c(\d+)(?:xc(\d+))?", low)
    if match:
        return (1, (int(match.group(1)), int(match.group(2) or -1)))
    titles = list(_FAMILY_TITLES.values())
    if name in titles:
        return (2, titles.index(name))
    if name == _GENERAL:
        return (4, 0)
    return (3, low)


def _sorted_tree(node: _Node) -> _Node:
    ordered = {k: _sorted_tree(node.children[k]) for k in sorted(node.children, key=_path_rank)}
    return _Node(count=node.count, children=ordered, columns=node.columns)


@functools.lru_cache(maxsize=8)
def _index_for(columns: tuple[str, ...]) -> BrowserIndex:
    labels = display_labels(columns)
    infos = [classify_column(c) for c in columns]
    base = {info.column: _base_path(info) for info in infos}
    leaf_sizes: dict[tuple[str, ...], int] = {}
    for path in base.values():
        leaf_sizes[path] = leaf_sizes.get(path, 0) + 1
    sub = {
        info.column: _subfamily(info.measurement)
        for info in infos
        if leaf_sizes[base[info.column]] > _SUBGROUP_MIN_LEAF
    }
    sub_sizes: dict[tuple[tuple[str, ...], str], int] = {}
    for col, name in sub.items():
        key = (base[col], name)
        sub_sizes[key] = sub_sizes.get(key, 0) + 1
    entries: list[FeatureEntry] = []
    root = _Node()
    for info in infos:
        path = base[info.column]
        if info.column in sub:
            name = sub[info.column]
            path = (*path, name if sub_sizes[(path, name)] >= _SUBGROUP_MIN_MEMBERS else _GENERAL)
        label = labels[info.column]
        where = " ".join(p for p in (info.channel, info.compartment) if p)
        leaf = label.replace(f" · {where}", "", 1) if where else label
        entries.append(FeatureEntry(column=info.column, label=label, leaf_label=leaf, path=path))
        node = root
        node.count += 1
        for name in path:
            node = node.children.setdefault(name, _Node())
            node.count += 1
        node.columns.append(info.column)
    return BrowserIndex(entries=tuple(entries), by_column={e.column: e for e in entries}, tree=_sorted_tree(root))


def build_index(columns: Iterable[object]) -> BrowserIndex:
    """Index ``columns`` (deduplicated, input order kept) for browsing; cached per column set."""
    return _index_for(tuple(dict.fromkeys(str(c) for c in columns)))


@functools.lru_cache(maxsize=8)
def _labels_for(columns: tuple[str, ...]) -> dict[str, str]:
    labels = {item["value"]: item["label"] for group in grouped_select_data(columns) for item in group["items"]}
    folded = Counter(label.casefold() for label in labels.values())
    for column, label in labels.items():
        source = classify_column(column).source
        if folded[label.casefold()] > 1 and source in ("gpu", "cp"):
            labels[column] = f"{label} · {source.upper()}"
    return labels


def display_labels(columns: Iterable[object]) -> dict[str, str]:
    """Short label per column, never carrying the preprocessing chain unless two columns need it.

    Uses :func:`feature_semantics.grouped_select_data`, which extends a label only where
    two would otherwise read the same (source, then image chain, then the raw name). Two
    labels that differ only in case ("Mean intensity" from GPU, "Mean Intensity" from
    CellProfiler) read the same to a user, so they gain their source too.
    """
    return dict(_labels_for(tuple(dict.fromkeys(str(c) for c in columns))))


# --------------------------------------------------------------------------- listing (pure)


@dataclass(frozen=True)
class BrowseView:
    """What the picker lists for one search/scope/path.

    ``path`` is the effective group path (single-child levels are descended
    automatically). ``groups`` are ``(name, full path, count)`` child groups, shown
    when browsing without a search; ``items`` are the features shown (capped at
    ``limit``), ``total`` how many matched before the cap.
    """

    path: tuple[str, ...]
    groups: tuple[tuple[str, tuple[str, ...], int], ...]
    items: tuple[FeatureEntry, ...]
    total: int
    searching: bool


def _clean_path(index: BrowserIndex, path: Sequence[str] | None) -> tuple[str, ...]:
    out: list[str] = []
    node = index.tree
    for name in path or ():
        child = node.children.get(str(name))
        if child is None:
            break
        out.append(str(name))
        node = child
    # Descend through levels with a single child group and nothing listed directly.
    while len(node.children) == 1 and not node.columns:
        name, node = next(iter(node.children.items()))
        out.append(name)
    return tuple(out)


def browse_view(
    index: BrowserIndex,
    *,
    query: str = "",
    scope: str = "all",
    path: Sequence[str] | None = None,
    memory: Mapping[str, Sequence[str]] | None = None,
    limit: int = DEFAULT_MAX_ITEMS,
) -> BrowseView:
    """List the groups and features for a search ``query`` in ``scope`` under ``path``.

    - ``scope="fav"`` / ``"recent"`` lists the starred / recently picked columns (in
      memory order), filtered by the query;
    - a non-empty query lists the matches under ``path``, best first (token-AND,
      see :func:`feature_semantics.search_features`);
    - otherwise it lists the child groups of ``path`` with counts, and the features
      filed directly at ``path``.
    """
    memory = memory or _EMPTY_MEMORY
    tokens = str(query or "").strip()
    if scope in ("fav", "recent"):
        wanted = [c for c in memory.get(scope, []) if c in index.by_column]
        order = [info.column for info in search_features(tokens, wanted)] if tokens else wanted
        remembered = [index.by_column[c] for c in order]
        return BrowseView(
            path=(), groups=(), items=tuple(remembered[:limit]), total=len(remembered), searching=bool(tokens)
        )
    where = _clean_path(index, path)
    if tokens:
        pool = index.columns_under(where)
        matches = [index.by_column[info.column] for info in search_features(tokens, pool)]
        return BrowseView(path=where, groups=(), items=tuple(matches[:limit]), total=len(matches), searching=True)
    node = index.node(where) or index.tree
    groups = tuple((name, (*where, name), child.count) for name, child in node.children.items())
    items = [index.by_column[c] for c in node.columns]
    return BrowseView(path=where, groups=groups, items=tuple(items[:limit]), total=len(items), searching=False)


def first_pick(view: BrowseView) -> str | None:
    """The column Enter picks: the first listed feature, or ``None`` when only groups are listed."""
    return view.items[0].column if view.items else None


# --------------------------------------------------------------------------- memory and selection (pure)


def _memory(memory: Mapping[str, Any] | None) -> dict[str, list[str]]:
    data = memory if isinstance(memory, Mapping) else {}
    return {key: [str(c) for c in data.get(key) or [] if c] for key in ("fav", "recent")}


def update_recent(memory: Mapping[str, Any] | None, column: str, limit: int = RECENT_LIMIT) -> dict[str, list[str]]:
    """``memory`` with ``column`` moved to the front of the recent list (deduplicated, capped)."""
    out = _memory(memory)
    out["recent"] = [column, *(c for c in out["recent"] if c != column)][:limit]
    return out


def toggle_favourite(memory: Mapping[str, Any] | None, column: str) -> dict[str, list[str]]:
    """``memory`` with ``column`` starred, or unstarred if it already was."""
    out = _memory(memory)
    out["fav"] = [c for c in out["fav"] if c != column] if column in out["fav"] else [*out["fav"], column]
    return out


def toggle_multi(value: Any, column: str) -> list[str]:
    """A multi-select value with ``column`` added, or removed if present."""
    current = [str(c) for c in value] if isinstance(value, list) else ([str(value)] if value else [])
    return [c for c in current if c != column] if column in current else [*current, column]


def picked_event(previous: Mapping[str, Any] | None, column: str) -> dict[str, Any]:
    """The next ``dvfb-picked`` event: always a new value, even when the same column is picked again."""
    n = int(previous.get("n", 0)) if isinstance(previous, Mapping) else 0
    return {"column": column, "n": n + 1}


def trigger_text(value: Any, index: BrowserIndex | None, *, multi: bool, placeholder: str) -> tuple[str, str]:
    """``(button text, tooltip)`` for the picker's trigger showing the current selection."""
    if multi:
        chosen = [str(c) for c in value] if isinstance(value, list) else []
        if not chosen:
            return placeholder, ""
        text = (
            f"{len(chosen)} features selected"
            if len(chosen) != 1
            else (index.by_column[chosen[0]].label if index and chosen[0] in index.by_column else chosen[0])
        )
        shown = "\n".join(chosen[:20]) + (f"\n... and {len(chosen) - 20} more" if len(chosen) > 20 else "")
        return text, shown
    if not value:
        return placeholder, ""
    column = str(value)
    entry = index.by_column.get(column) if index else None
    return (entry.label if entry else column), column


# --------------------------------------------------------------------------- components


_KEYBOARD_JS = """
function(children, id) {
    const ns = window.__bfsFeatureBrowser = window.__bfsFeatureBrowser || {};
    const mark = function (items, idx) {
        items.forEach(function (el, i) {
            const on = i === idx;
            el.setAttribute('data-fb-active', on ? '1' : '0');
            el.style.outline = on ? '2px solid var(--mantine-primary-color-filled)' : '';
            el.style.outlineOffset = on ? '-2px' : '';
            el.style.borderRadius = 'var(--mantine-radius-sm)';
            if (on && el.scrollIntoView) { el.scrollIntoView({block: 'nearest'}); }
        });
    };
    if (!ns.installed) {
        ns.installed = true;
        document.addEventListener('keydown', function (ev) {
            if (!['ArrowDown', 'ArrowUp', 'Enter'].includes(ev.key)) { return; }
            const t = ev.target;
            const panel = t && t.closest ? t.closest('[data-fb-panel]') : null;
            // Only the search box drives the highlight: Clear, Done, a star, a focused
            // result and the scope control keep their own Enter and arrow keys.
            if (!panel || t.tagName !== 'INPUT' || !['text', 'search'].includes(t.type)) { return; }
            const items = Array.from(panel.querySelectorAll('[data-fb-item]'));
            if (!items.length) { return; }
            let idx = items.findIndex(function (el) { return el.getAttribute('data-fb-active') === '1'; });
            if (ev.key === 'Enter') {
                const row = items[Math.max(0, idx)];
                const target = row.querySelector('[data-fb-pick]') || row;
                ev.preventDefault();
                ev.stopPropagation();
                target.click();
                return;
            }
            ev.preventDefault();
            idx = ev.key === 'ArrowDown' ? Math.min(items.length - 1, idx + 1) : Math.max(0, idx - 1);
            mark(items, idx);
        }, true);
    }
    setTimeout(function () {
        const panel = document.querySelector('[data-fb-panel="' + id.pid + '"]');
        if (panel) { mark(Array.from(panel.querySelectorAll('[data-fb-item]')), 0); }
    }, 0);
    return window.dash_clientside.no_update;
}
"""

# Loads an instance's favourites and recent picks the first time its popover opens
# (not at page load: every instance answering at once set off React 19's "Maximum
# update depth exceeded" on about half of the loads once the rail held four).
_LOAD_MEMORY_JS = (
    """
function(opened, id, current) {
    if (!opened || (current && Array.isArray(current.fav))) { return window.dash_clientside.no_update; }
    const empty = {fav: [], recent: []};
    try {
        const raw = window.localStorage.getItem('"""
    + _STORAGE_PREFIX
    + """' + id.pid);
        const data = raw ? JSON.parse(raw) : null;
        return (data && typeof data === 'object') ? data : empty;
    } catch (e) {
        return empty;
    }
}
"""
)

_SAVE_MEMORY_JS = (
    """
function(memory, id) {
    try {
        if (memory) { window.localStorage.setItem('"""
    + _STORAGE_PREFIX
    + """' + id.pid, JSON.stringify(memory)); }
    } catch (e) {}
    return window.dash_clientside.no_update;
}
"""
)


def icon(name: str, width: int = 16) -> Any:
    """A DashIconify icon (imported lazily so the pure helpers need no Dash)."""
    from dash_iconify import DashIconify

    return DashIconify(icon=name, width=width)


def attrs(values: Mapping[str, Any]) -> dict[str, Any]:
    """``data-*``/``aria-*`` props as a plain dict, to splat into a Dash component."""
    return dict(values)


def feature_browser(
    pid: str,
    *,
    label: str | None = None,
    source: str = "numeric",
    columns: Sequence[str] | None = None,
    multi: bool = False,
    show_value: bool = True,
    value: Any = None,
    placeholder: str = "Choose a feature",
    button_text: str = "Browse features",
    max_items: int = DEFAULT_MAX_ITEMS,
    width: int = 420,
) -> Any:
    """A feature picker instance under the id prefix ``pid``.

    Args:
        pid: Unique instance id; every component id carries it.
        label: Optional field label above the trigger.
        source: Column set from :data:`SOURCES` (``numeric`` = every numeric feature,
            ``profile`` = morphology/intensity/texture/neighbors for an embedding,
            ``measurement`` = every measurement family, ``all`` = every column).
        columns: An explicit column list instead of ``source``.
        multi: Pick several columns (``dvfb-value`` holds a list); the picker stays open.
        show_value: Show the selection on the trigger. ``False`` makes an action button
            (``button_text``), for consumers that read ``dvfb-picked``.
        value: Initial selection.
        max_items: Most features listed at once (the count says how many matched).
        width: Dropdown width in px.
    """
    import dash_mantine_components as dmc
    from dash import dcc, html

    if source not in SOURCES:
        raise ValueError(f"Unknown feature source {source!r}. Use one of {list(SOURCES)}.")
    if multi and value is not None and not isinstance(value, list):
        value = [value]
    config = {
        "source": source,
        "columns": list(columns) if columns is not None else None,
        "multi": bool(multi),
        "show_value": bool(show_value),
        "placeholder": placeholder,
        "max_items": int(max_items),
    }
    # The trigger shows the initial selection from the start (its callback only
    # follows later changes), labelled from the picked columns alone.
    shown_text, shown_title = trigger_text(
        value,
        build_index(value if isinstance(value, list) else [value] if value else []),
        multi=multi,
        placeholder=placeholder,
    )
    if show_value:
        trigger_child = dmc.Button(
            shown_text,
            id=fb_id("trigger", pid),
            variant="default",
            size="xs",
            fullWidth=True,
            justify="space-between",
            rightSection=icon("tabler:selector", 14),
            styles={"label": {"overflow": "hidden", "textOverflow": "ellipsis"}},
        )
    else:
        trigger_child = dmc.Button(
            button_text,
            id=fb_id("trigger", pid),
            variant="light",
            size="xs",
            leftSection=icon("tabler:list-search", 14),
        )
    trigger = html.Div(trigger_child, id=fb_id("trigger-wrap", pid), title=shown_title if show_value else "")
    multi_actions = (
        [
            dmc.Group(
                [
                    dmc.Button("Select all shown", id=fb_id("select-shown", pid), size="compact-xs", variant="subtle"),
                    dmc.Button("Clear", id=fb_id("clear", pid), size="compact-xs", variant="subtle", color="gray"),
                    dmc.Button("Done", id=fb_id("done", pid), size="compact-xs", variant="light"),
                ],
                gap=4,
                justify="flex-end",
            )
        ]
        if multi
        else []
    )
    panel = html.Div(
        [
            dmc.TextInput(
                id=fb_id("search", pid),
                placeholder="Search features, e.g. nuc mean C1",
                value="",
                debounce=150,
                size="xs",
                leftSection=icon("tabler:search", 14),
            ),
            dmc.SegmentedControl(
                id=fb_id("scope", pid),
                data=[
                    {"value": "all", "label": "All"},
                    {"value": "fav", "label": "Favourites"},
                    {"value": "recent", "label": "Recent"},
                ],
                value="all",
                size="xs",
                fullWidth=True,
            ),
            html.Div(id=fb_id("crumbs", pid)),
            html.Div(
                id=fb_id("results", pid),
                style={"maxHeight": "340px", "overflowY": "auto", "overflowX": "hidden"},
            ),
            dmc.Text(id=fb_id("count", pid), size="xs", c="dimmed"),
            *multi_actions,
        ],
        style={"display": "flex", "flexDirection": "column", "gap": "6px"},
        **attrs({"data-fb-panel": str(pid)}),
    )
    picker = dmc.Popover(
        [dmc.PopoverTarget(trigger), dmc.PopoverDropdown(panel)],
        id=fb_id("popover", pid),
        opened=False,
        width=width,
        position="bottom-start",
        shadow="md",
        trapFocus=True,
        closeOnEscape=True,
        withinPortal=True,
    )
    # The stores a callback reads start non-null: a dcc.Store mounted with data=None
    # reports a data change as the page loads, which ran every instance's render,
    # trigger and pick-target callbacks for nothing (13 requests with four instances).
    # Nothing picked is "" (or [] when multi) and no event yet is {}.
    stores = [
        dcc.Store(id=fb_id("value", pid), data=value if value is not None else ([] if multi else "")),
        dcc.Store(id=fb_id("picked", pid), data={}),
        dcc.Store(id=fb_id("memory", pid), data={}),
        dcc.Store(id=fb_id("path", pid), data=[]),
        dcc.Store(id=fb_id("config", pid), data=config),
        dcc.Store(id=fb_id("kbd", pid), data=None),
        dcc.Store(id=fb_id("saved", pid), data=None),
    ]
    children: list[Any] = [picker, *stores]
    if label:
        children.insert(0, dmc.Text(label, size="xs", fw=500))
    return html.Div(children, id=fb_id("root", pid))


def _results_children(pid: str, view: BrowseView, selected: set[str], favourites: set[str], query: str) -> list[Any]:
    import dash_mantine_components as dmc
    from dash import html

    tokens = [t for t in query.split() if t]
    rows: list[Any] = []
    for name, full, count in view.groups:
        rows.append(
            html.Div(
                dmc.NavLink(
                    label=name,
                    id=fb_id("group", pid, path=json.dumps(list(full))),
                    rightSection=dmc.Badge(f"{count:,}", size="xs", variant="light", color="gray"),
                    leftSection=icon("tabler:folder", 14),
                    style={"padding": "4px 8px"},
                    **attrs({"data-fb-pick": "1"}),
                ),
                **attrs({"data-fb-item": "group"}),
            )
        )
    for entry in view.items:
        text = entry.label if (view.searching or not view.path or view.path != entry.path) else entry.leaf_label
        label: Any = dmc.Highlight(text, highlight=tokens, size="sm") if tokens else text
        starred = entry.column in favourites
        rows.append(
            html.Div(
                [
                    html.Div(
                        dmc.NavLink(
                            label=label,
                            description=" › ".join(entry.path) if view.searching or view.path != entry.path else None,
                            id=fb_id("item", pid, col=entry.column),
                            active=entry.column in selected,
                            variant="light",
                            style={"padding": "3px 8px"},
                            **attrs({"data-fb-pick": "1"}),
                        ),
                        title=entry.column,
                        style={"flex": "1", "minWidth": 0},
                    ),
                    dmc.ActionIcon(
                        icon("tabler:star-filled" if starred else "tabler:star", 14),
                        id=fb_id("star", pid, col=entry.column),
                        variant="subtle",
                        color="yellow" if starred else "gray",
                        size="sm",
                        **attrs({"aria-label": ("Unstar " if starred else "Star ") + entry.column}),
                    ),
                ],
                style={"display": "flex", "alignItems": "center", "gap": "2px"},
                **attrs({"data-fb-item": "feature", "data-fb-col": entry.column}),
            )
        )
    if not rows:
        rows.append(dmc.Text("No features match.", size="sm", c="dimmed", p="xs"))
    return rows


def _crumb_children(pid: str, view: BrowseView, scope: str) -> list[Any]:
    import dash_mantine_components as dmc

    if scope != "all":
        return []
    parts: list[Any] = [
        dmc.Button(
            "All features",
            id=fb_id("crumb", pid, path=json.dumps([])),
            size="compact-xs",
            variant="subtle",
        )
    ]
    for depth, name in enumerate(view.path, start=1):
        parts.append(dmc.Text("›", size="xs", c="dimmed"))
        parts.append(
            dmc.Button(
                name,
                id=fb_id("crumb", pid, path=json.dumps(list(view.path[:depth]))),
                size="compact-xs",
                variant="subtle",
            )
        )
    return [dmc.Group(parts, gap=2, wrap="wrap")]


def count_text(view: BrowseView) -> str:
    """The line under the list: how many features are listed, matched or cut off."""
    if view.total > len(view.items):
        noun = "matches" if view.searching else "features"
        return f"Showing {len(view.items):,} of {view.total:,} {noun} — type to narrow"
    if view.searching:
        return "1 match" if view.total == 1 else f"{view.total:,} matches"
    listed = sum(count for _, _, count in view.groups) + len(view.items)
    return "1 feature" if listed == 1 else f"{listed:,} features"


def components(ctx: Any) -> list[Any]:
    """One action button per ``ctx.browse_targets`` entry (``[]`` without targets).

    Each is ``feature_browser(pid, show_value=False)``; :func:`register` writes its
    picks into the mapped Output. Instances placed elsewhere are built with
    :func:`feature_browser` directly.
    """
    wiring = wiring_from_ctx(ctx)
    return [
        feature_browser(pid, show_value=False, button_text="Browse", source="numeric")
        for pid, _ in wiring.browse_targets
    ]


# --------------------------------------------------------------------------- callbacks


def _triggered_value(ctx_obj: Any) -> Any:
    triggered = getattr(ctx_obj, "triggered", None) or []
    return triggered[0].get("value") if triggered else None


def append_pick(current: Any, picked: Any) -> Any:
    """``current`` (a multi-select's list) with the picked column added once (pure; ``no_update`` without a pick)."""
    from dash import no_update

    if not isinstance(picked, Mapping) or not picked.get("column"):
        return no_update
    values = list(current) if isinstance(current, (list, tuple)) else ([] if current in (None, "") else [current])
    column = str(picked["column"])
    return values if column in values else [*values, column]


def _register_targets(app: Any, wiring: BrowserWiring) -> None:
    """Write each browse target's picks into its Output, once per instance and app."""
    from dash import Input, Output, State, callback, no_update

    done: set[str] = getattr(app, _TARGETS_ATTR, set())
    setattr(app, _TARGETS_ATTR, done)

    def _to_target(picked: Any) -> Any:
        if isinstance(picked, Mapping) and picked.get("column"):
            return picked["column"]
        return no_update

    for pid, target in wiring.browse_targets:
        if pid in done:
            continue
        done.add(pid)
        append = isinstance(target, tuple) and len(target) == 2 and target[1] == "append"
        output = target[0] if isinstance(target, tuple) else target
        out = Output(output.component_id, output.component_property, allow_duplicate=True)
        picked = Input(fb_id("picked", pid), "data")
        if append:
            current = State(output.component_id, output.component_property)
            callback(out, picked, current, prevent_initial_call=True)(append_pick_callback)
        else:
            callback(out, picked, prevent_initial_call=True)(_to_target)


def append_pick_callback(picked: Any, current: Any) -> Any:
    """The append target's callback: the multi-select's list with the pick added."""
    return append_pick(current, picked)


def register(app: Any, ctx: Any) -> None:
    """Register the callbacks that serve every :func:`feature_browser` instance (idempotent per app).

    Callbacks go on Dash's global registry like every other dashboard module's.
    ``ctx.browse_targets`` are wired on every call, each instance once per app, so a
    module that places its own Browse buttons can register them after another
    module registered the shared callbacks.
    """
    from dash import ALL, MATCH, Input, Output, State, callback, clientside_callback, no_update
    from dash import ctx as dash_ctx

    wiring = wiring_from_ctx(ctx)
    _register_targets(app, wiring)
    if getattr(app, _REGISTERED_ATTR, False):
        return
    setattr(app, _REGISTERED_ATTR, True)

    def index_for(config: Mapping[str, Any] | None) -> BrowserIndex:
        config = config or {}
        explicit = config.get("columns")
        cols = list(explicit) if explicit is not None else wiring.columns(str(config.get("source") or "numeric"))
        return build_index(cols)

    def view_for(config, query, scope, path, memory) -> BrowseView:
        return browse_view(
            index_for(config),
            query=query or "",
            scope=scope or "all",
            path=path or [],
            memory=_memory(memory),
            limit=int((config or {}).get("max_items") or DEFAULT_MAX_ITEMS),
        )

    @callback(
        Output(fb_id("results", MATCH), "children"),
        Output(fb_id("crumbs", MATCH), "children"),
        Output(fb_id("count", MATCH), "children"),
        Input(fb_id("search", MATCH), "value"),
        Input(fb_id("scope", MATCH), "value"),
        Input(fb_id("path", MATCH), "data"),
        Input(fb_id("memory", MATCH), "data"),
        Input(fb_id("value", MATCH), "data"),
        Input(fb_id("popover", MATCH), "opened"),
        State(fb_id("config", MATCH), "data"),
        State(fb_id("root", MATCH), "id"),
        # Every popover starts closed with nothing listed: no work (and no re-render
        # of each instance) at page load.
        prevent_initial_call=True,
    )
    def _render(query, scope, path, memory, value, opened, config, root_id):
        if not opened:
            return [], [], ""
        pid = root_id["pid"]
        view = view_for(config, query, scope, path, memory)
        selected = set(value) if isinstance(value, list) else ({str(value)} if value else set())
        if not (config or {}).get("show_value", True):
            selected = set()
        favourites = set(_memory(memory)["fav"])
        return (
            _results_children(pid, view, selected, favourites, str(query or "")),
            _crumb_children(pid, view, scope or "all"),
            count_text(view),
        )

    @callback(
        Output(fb_id("path", MATCH), "data"),
        Input(fb_id("group", MATCH, path=ALL), "n_clicks"),
        Input(fb_id("crumb", MATCH, path=ALL), "n_clicks"),
        prevent_initial_call=True,
    )
    def _navigate(_groups, _crumbs):
        trig = dash_ctx.triggered_id
        if not isinstance(trig, Mapping) or not _triggered_value(dash_ctx):
            return no_update
        return json.loads(trig["path"])

    @callback(
        Output(fb_id("value", MATCH), "data"),
        Output(fb_id("picked", MATCH), "data"),
        Output(fb_id("memory", MATCH), "data"),
        Output(fb_id("popover", MATCH), "opened"),
        Output(fb_id("search", MATCH), "value"),
        Input(fb_id("item", MATCH, col=ALL), "n_clicks"),
        Input(fb_id("star", MATCH, col=ALL), "n_clicks"),
        Input(fb_id("search", MATCH), "n_submit"),
        State(fb_id("search", MATCH), "value"),
        State(fb_id("scope", MATCH), "value"),
        State(fb_id("path", MATCH), "data"),
        State(fb_id("value", MATCH), "data"),
        State(fb_id("picked", MATCH), "data"),
        State(fb_id("memory", MATCH), "data"),
        State(fb_id("config", MATCH), "data"),
        prevent_initial_call=True,
    )
    def _pick(_items, _stars, _submit, query, scope, path, value, picked, memory, config):
        trig = dash_ctx.triggered_id
        if not isinstance(trig, Mapping) or not _triggered_value(dash_ctx):
            return no_update, no_update, no_update, no_update, no_update
        kind = trig.get("type")
        if kind == "dvfb-star":
            return no_update, no_update, toggle_favourite(memory, trig["col"]), no_update, no_update
        if kind == "dvfb-item":
            column = str(trig["col"])
        else:  # Enter in the search box with no highlighted row (keyboard fallback)
            column = first_pick(view_for(config, query, scope, path, memory)) or ""
            if not column:
                return no_update, no_update, no_update, no_update, no_update
        new_memory = update_recent(memory, column)
        if (config or {}).get("multi"):
            return toggle_multi(value, column), picked_event(picked, column), new_memory, no_update, no_update
        return column, picked_event(picked, column), new_memory, False, ""

    @callback(
        Output(fb_id("value", MATCH), "data", allow_duplicate=True),
        Output(fb_id("popover", MATCH), "opened", allow_duplicate=True),
        Input(fb_id("select-shown", MATCH), "n_clicks"),
        Input(fb_id("clear", MATCH), "n_clicks"),
        Input(fb_id("done", MATCH), "n_clicks"),
        State(fb_id("search", MATCH), "value"),
        State(fb_id("scope", MATCH), "value"),
        State(fb_id("path", MATCH), "data"),
        State(fb_id("value", MATCH), "data"),
        State(fb_id("memory", MATCH), "data"),
        State(fb_id("config", MATCH), "data"),
        prevent_initial_call=True,
    )
    def _multi_actions(_shown, _clear, _done, query, scope, path, value, memory, config):
        trig = dash_ctx.triggered_id
        if not isinstance(trig, Mapping) or not _triggered_value(dash_ctx):
            return no_update, no_update
        kind = trig.get("type")
        if kind == "dvfb-done":
            return no_update, False
        if kind == "dvfb-clear":
            return [], no_update
        view = view_for(config, query, scope, path, memory)
        current = [str(c) for c in value] if isinstance(value, list) else []
        return [*current, *(e.column for e in view.items if e.column not in current)], no_update

    @callback(
        Output(fb_id("trigger", MATCH), "children"),
        Output(fb_id("trigger-wrap", MATCH), "title"),
        Input(fb_id("value", MATCH), "data"),
        State(fb_id("config", MATCH), "data"),
        # feature_browser() renders the initial selection.
        prevent_initial_call=True,
    )
    def _trigger(value, config):
        config = config or {}
        if not config.get("show_value", True):
            return no_update, no_update
        index = index_for(config)
        return trigger_text(
            value, index, multi=bool(config.get("multi")), placeholder=str(config.get("placeholder") or "")
        )

    clientside_callback(
        _LOAD_MEMORY_JS,
        Output(fb_id("memory", MATCH), "data", allow_duplicate=True),
        Input(fb_id("popover", MATCH), "opened"),
        State(fb_id("memory", MATCH), "id"),
        State(fb_id("memory", MATCH), "data"),
        prevent_initial_call=True,
    )
    clientside_callback(
        _SAVE_MEMORY_JS,
        Output(fb_id("saved", MATCH), "data"),
        Input(fb_id("memory", MATCH), "data"),
        State(fb_id("memory", MATCH), "id"),
        prevent_initial_call=True,
    )
    clientside_callback(
        _KEYBOARD_JS,
        Output(fb_id("kbd", MATCH), "data"),
        Input(fb_id("results", MATCH), "children"),
        State(fb_id("root", MATCH), "id"),
        prevent_initial_call=True,
    )
