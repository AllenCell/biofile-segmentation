"""
Lineage-graph utilities for the interactive Data Viewer (feature F7).

A lineage graph is a ``{child_track_id: [parent_track_id, ...]}`` mapping (the
same shape returned by :func:`bfs2.visualization.napari_viewer.load_lineage_graph_from_json`).
This module locates the per-scene ``tracking_data.json`` a BFS2 project writes
under ``tracked/<base>_tracked/<scene>/``, derives the clicked track's
parent/daughter group for cross-filtering, and renders an interactive Plotly
tree whose nodes carry ``customdata[0] = track_id`` so clicks map back to tracks.

All heavy/optional imports (plotly) stay INSIDE the figure builder so importing
this module costs nothing; ``load_lineage`` imports the napari JSON reader
lazily (it pulls in scipy/numpy) only when actually resolving a graph.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .track_data import TrackingRun

logger = logging.getLogger(__name__)

__all__ = [
    "build_lineage_tree_figure",
    "exact_tracks_bounds",
    "lineage_ancestors",
    "lineage_layout",
    "lineage_subgraph",
    "lineage_subtree_bounds",
    "lineage_tree_group",
    "load_lineage",
    "load_track_time_spans",
    "parent_daughter_group",
    "resolve_lineage_json",
    "subtree_for_tracks",
    "union_subtree_bounds",
]

# Fixed per-track horizontal spacing and per-generation vertical spacing (px).
# Trees can be huge; rather than compress everything into a fixed canvas we size
# the figure by node/generation count using these constants, and the app puts the
# figure in a both-axes scroll container. Tuned to match the napari "export tree
# as SVG" dendrogram density.
_X_SPACING = 46.0
_Y_SPACING = 70.0
# Outer figure padding so edge nodes/labels aren't clipped against the scroll box.
_PAD_X = 90.0
_PAD_Y = 70.0


def resolve_lineage_json(project_root: str | Path, scene: str | None) -> str | None:
    """Locate the per-scene ``tracking_data.json`` under ``tracked/``.

    The lineage must describe the tracks the Data Viewer joined, so it comes from
    the run whose LUT the store joins for the scene (the run
    :func:`bfs2.analytics.track_data.discover_sources` selects, matched on the
    normalized scene token): that run folder's ``tracking_data.json``, or ``None``
    with a logged reason when the folder has none (another run's lineage numbers
    other tracks). With no ``scene``, the first joined run that has one answers.

    A scene no run gave a LUT keeps the older scan: a ``*_tracked`` subdir holding
    a per-scene folder (matched on the normalized scene token) that contains
    ``tracking_data.json`` and no LUT. Returns the resolved path string, or
    ``None`` when no such file exists.

    The joined runs are the latest Data Viewer store's over ``project_root`` in this
    process (:func:`bfs2.analytics.track_data.store_tracking_runs`), else the runs on
    disk. Cached on ``(project_root, scene, those runs)``: the Data Viewer re-resolves
    + re-reads the lineage on every ``dv-panels`` change (a right-click config edit
    re-fires the lineage callback), so an uncached disk scan + JSON re-parse made
    every edit feel laggy. A store rebuilt over a newer run therefore resolves anew,
    while a newer run on disk does not move the lineage off the tracks the current
    store joined.
    """
    from .track_data import store_tracking_runs

    return _resolve_lineage_json_cached(str(project_root), scene, store_tracking_runs(project_root))


@functools.lru_cache(maxsize=64)
def _resolve_lineage_json_cached(
    project_root: str, scene: str | None, store_runs: tuple[tuple[TrackingRun, ...], str | None] | None = None
) -> str | None:
    from .track_data import _LUT_NAME, _runs_per_scene, list_tracking_runs, norm_scene_value

    tracked_root = Path(project_root) / "tracked"
    if not tracked_root.is_dir():
        return None

    token = norm_scene_value(scene) if scene else None
    runs, selection = store_runs if store_runs is not None else (tuple(list_tracking_runs(project_root)), None)
    joined = {key: picked.lut for key, picked in _runs_per_scene(runs, selection).items() if picked.lut is not None}
    for key, run in joined.items():
        if token is not None and key != token:
            continue
        json_path = Path(run.lut).parent / "tracking_data.json"
        if json_path.is_file():
            return str(json_path)
        if token is not None:
            logger.warning(
                "Data Viewer: no lineage for scene %s. Its joined tracking run '%s' wrote no tracking_data.json, "
                "and another run's lineage would number other tracks than the joined track ids.",
                scene,
                run.name,
            )
            return None

    lut_folders = {Path(run.lut).parent for run in runs if run.lut}
    for subdir in sorted(tracked_root.iterdir()):
        if not (subdir.is_dir() and subdir.name.endswith("_tracked")):
            continue
        # A folder holding a LUT is a run, so never legacy: ``runs`` may be the store's, which
        # predate a run written after it was built, and that run's lineage numbers tracks the
        # store never joined.
        scene_folders = [
            p
            for p in subdir.iterdir()
            if p.is_dir()
            and p not in lut_folders
            and norm_scene_value(p.name) not in joined
            and not (p / _LUT_NAME).is_file()
        ]
        if token is not None:
            match = next((p for p in scene_folders if norm_scene_value(p.name) == token), None)
            candidates = [match] if match is not None else []
        else:
            candidates = scene_folders
        for scene_folder in candidates:
            json_path = scene_folder / "tracking_data.json"
            if json_path.is_file():
                return str(json_path)

    return None


def load_lineage(project_root: str | Path, scene: str | None) -> dict[int, list[int]]:
    """Load the ``child -> [parents]`` lineage graph for ``scene``.

    Resolves ``tracked/<base>_tracked/<scene>/tracking_data.json`` via
    :func:`resolve_lineage_json` and parses it with the shared napari reader
    :func:`bfs2.visualization.napari_viewer.load_lineage_graph_from_json`.
    Returns an empty dict when the tracking JSON is absent.
    """
    json_path = resolve_lineage_json(project_root, scene)
    stamp = _file_stamp(json_path)
    if json_path is None or stamp is None:
        return {}
    # Return a FRESH dict of fresh lists each call so a caller can't mutate the
    # cached (tuple-valued) parse.
    return {k: list(v) for k, v in _load_lineage_cached(json_path, stamp).items()}


def _file_stamp(path: str | None) -> tuple[int, int] | None:
    """``(mtime_ns, size)`` of ``path``, or ``None`` when it is absent or unreadable.

    The parse caches key on it beside the path: a re-run into the same folder rewrites
    ``tracking_data.json`` in place, and a path-only key served the old parse.
    """
    if path is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


@functools.lru_cache(maxsize=16)
def _load_lineage_cached(json_path: str, stamp: tuple[int, int] | None = None) -> dict[int, tuple[int, ...]]:
    """Parse + cache the lineage graph for a resolved json path (immutable values); ``stamp`` keys a rewrite."""
    from bfs2.visualization.napari_viewer import load_lineage_graph_from_json

    return {int(k): tuple(v) for k, v in load_lineage_graph_from_json(json_path).items()}


def load_frame_statistics(project_root: str | Path, scene: str | None) -> list[dict]:
    """Load the tracker's per-frame ``frame_statistics.csv`` rows for ``scene``.

    ``frame_statistics.csv`` sits beside the scene's ``tracking_data.json`` (same
    directory, resolved via :func:`resolve_lineage_json`) and records the
    authoritative per-timepoint ``new_object_count`` / ``lost_object_count`` /
    ``split_object_count`` / ``merged_object_count`` (+ ``merged_object_ids``) /
    ``total_objects``. Returns ``[]`` when the file is absent.
    """
    import csv

    json_path = resolve_lineage_json(project_root, scene)
    if json_path is None:
        return []
    fs_path = Path(json_path).parent / "frame_statistics.csv"
    if not fs_path.exists():
        return []
    with open(fs_path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_track_time_spans(project_root: str | Path, scene: str | None) -> dict[int, tuple[int, int]]:
    """Load each track's ``(t_start, t_end)`` timepoint span for ``scene``.

    Reads the per-scene ``tracking_data.json`` (resolved via
    :func:`resolve_lineage_json`) and, for every ``track_id`` key, returns the
    min/max ``timepoint`` across its nuclei. The track ids here are the SAME
    domain as :func:`load_lineage` and the merged DuckDB ``track_id`` (the JSON
    ``tracks`` dict is keyed by ``track_id``). Returns an empty dict when no
    tracking JSON exists, so the figure falls back to generation-based Y.
    """
    json_path = resolve_lineage_json(project_root, scene)
    stamp = _file_stamp(json_path)
    if json_path is None or stamp is None:
        return {}
    # Shallow copy: span values are immutable tuples, so the cached entry is safe.
    return dict(_load_time_spans_cached(json_path, stamp))


@functools.lru_cache(maxsize=16)
def _load_time_spans_cached(json_path: str, stamp: tuple[int, int] | None = None) -> dict[int, tuple[int, int]]:
    """Parse + cache each track's (t_start, t_end) span for a resolved json path; ``stamp`` keys a rewrite."""
    import json

    try:
        with open(json_path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}

    spans: dict[int, tuple[int, int]] = {}
    for tid_str, nuclei in data.get("tracks", {}).items():
        times = [int(n["timepoint"]) for n in nuclei if n.get("timepoint") is not None]
        if not times:
            continue
        try:
            tid = int(tid_str)
        except (TypeError, ValueError):
            continue
        spans[tid] = (min(times), max(times))
    return spans


def parent_daughter_group(graph: dict[int, list[int]], track_id: int) -> list[int]:
    """Return the clicked track plus its direct parent(s) and direct daughter(s).

    ``graph`` is ``{child: [parents]}``. The group is the union of ``track_id``,
    its direct parents (``graph.get(track_id, [])``) and its direct daughters
    (every child whose parent list contains ``track_id``). The result is a
    sorted, de-duplicated list of integer track ids.
    """
    tid = int(track_id)
    group: set[int] = {tid}
    # Direct parents of the clicked track.
    group.update(int(p) for p in graph.get(tid, []))
    # Direct daughters: tracks listing the clicked track as a parent.
    for child, parents in graph.items():
        if tid in (int(p) for p in parents):
            group.add(int(child))
    return sorted(group)


def lineage_subtree_bounds(
    graph: dict[int, list[int]],
    track_id: int,
    time_spans: dict[int, tuple[int, int]] | None = None,
) -> tuple[float, float, float, float] | None:
    """Axis bounds ``(x_min, x_max, y_min, y_max)`` around a track's subtree.

    The "subtree" is :func:`parent_daughter_group` — the clicked track plus its
    direct parent(s) and direct daughter(s). Coordinates come from
    :func:`lineage_layout` (``track_id -> (x, gen)``); the X extent spans those
    nodes' X positions.

    The Y extent is computed in the SAME units :func:`build_lineage_tree_figure`
    draws: when ``time_spans`` (``track_id -> (t_start, t_end)``, e.g. from
    :func:`load_track_time_spans`) is supplied, Y spans the subtree's real
    timepoints (top ``t_start`` .. bottom ``t_end``) so a focus zoom on a
    timepoint axis pins the correct window; otherwise Y spans the generation
    rows (top ``gen`` to bottom ``gen + 0.8``, matching the figure's generation
    segments). Tracks missing from ``time_spans`` fall back to their generation
    row, mirroring the figure's ``_y_top_bottom``. A little padding is added on
    each side so the focused subtree isn't flush to the edge.

    Returns ``None`` when ``track_id`` is absent from the graph (i.e. has no
    position), so the caller can skip focusing.
    """
    positions = lineage_layout(graph)
    tid = int(track_id)
    if tid not in positions:
        return None

    group = parent_daughter_group(graph, tid)
    members = [n for n in group if n in positions]
    if not members:
        return None

    spans = {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}

    def _y_top_bottom(node: int) -> tuple[float, float]:
        # Mirror build_lineage_tree_figure._y_top_bottom: real timepoints when a
        # span exists, otherwise the generation row (top=gen, bottom=gen+0.8).
        if node in spans:
            t0, t1 = spans[node]
            return float(t0), float(t1)
        gen = positions[node][1]
        return gen, gen + 0.8

    xs = [positions[n][0] for n in members]
    y_tops = [_y_top_bottom(n)[0] for n in members]
    y_bottoms = [_y_top_bottom(n)[1] for n in members]

    x_pad = 1.0
    # Pad Y proportionally to its scale: a small fraction of the spanned range
    # (timepoint axes span many units), with a small floor for tiny/zero spans.
    y_pad = max(0.6, 0.1 * (max(y_bottoms) - min(y_tops)))
    return (
        min(xs) - x_pad,
        max(xs) + x_pad,
        min(y_tops) - y_pad,
        max(y_bottoms) + y_pad,
    )


def subtree_for_tracks(graph: dict[int, list[int]], track_ids: list[int]) -> list[int]:
    """Union of each focus track's parent/daughter group over a SET of tracks.

    ``graph`` is ``{child: [parents]}``. For every id in ``track_ids`` this takes
    :func:`parent_daughter_group` (the track plus its direct parent(s) and direct
    daughter(s)) and unions them, so the result is every track id comprising the
    focus set's combined immediate lineage. The result is a sorted, de-duplicated
    list of integer track ids. An empty ``track_ids`` yields an empty list (the
    caller then renders the full tree). Ids absent from the graph still contribute
    themselves (mirroring :func:`parent_daughter_group`).
    """
    group: set[int] = set()
    for tid in track_ids:
        group.update(parent_daughter_group(graph, int(tid)))
    return sorted(group)


def _walk(starts: list[int], links: dict[int, list[int]]) -> set[int]:
    """Every node reachable from ``starts`` along ``links`` (starts included, cycle-safe)."""
    seen: set[int] = set()
    stack = list(starts)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(links.get(node, ()))
    return seen


def lineage_ancestors(graph: dict[int, list[int]], track_ids: list[int]) -> list[int]:
    """The ``track_ids`` plus every ancestor up to their root(s), sorted.

    ``graph`` is ``{child: [parents]}``; this is the path from each track back to
    the founder cell(s) of its tree (a merge contributes both parents' ancestry).
    Ids absent from the graph contribute themselves.
    """
    parents = {int(c): [int(p) for p in ps] for c, ps in graph.items()}
    return sorted(_walk([int(t) for t in track_ids], parents))


def lineage_tree_group(graph: dict[int, list[int]], track_ids: list[int]) -> list[int]:
    """Every track in the whole lineage tree(s) containing ``track_ids``, sorted.

    Walks parents up from each track to its root(s) — the ancestors with no parent
    — then collects every descendant of those roots, so clicking any leaf of an
    organoid grown from one founder cell yields the founder's entire tree. A tree
    never pulls in an unrelated root: only roots reached from ``track_ids`` seed
    the descent. The parent and child maps are built once (O(n) per call, no
    per-track graph scans). Ids absent from the graph contribute themselves; a
    pure cycle with no root descends from its ancestors instead.
    """
    parents = {int(c): [int(p) for p in ps] for c, ps in graph.items()}
    children, _roots, _nodes = _reverse_graph(graph)
    seeds = [int(t) for t in track_ids]
    ancestors = _walk(seeds, parents)
    roots = [n for n in ancestors if not parents.get(n)]
    return sorted(_walk(roots or sorted(ancestors), children) | set(seeds))


def lineage_subgraph(graph: dict[int, list[int]], track_ids: list[int]) -> dict[int, list[int]]:
    """Restrict ``graph`` to ``track_ids``: ``{track: [parents also kept]}``.

    Every kept track becomes a key (a root maps to ``[]``) so a single-track tree
    still lays out as one bar.
    """
    keep = {int(t) for t in track_ids}
    return {n: [int(p) for p in graph.get(n, []) if int(p) in keep] for n in sorted(keep)}


def union_subtree_bounds(
    graph: dict[int, list[int]],
    track_ids: list[int],
    time_spans: dict[int, tuple[int, int]] | None = None,
) -> tuple[float, float, float, float] | None:
    """Axis bounds ``(x_min, x_max, y_min, y_max)`` around a SET of focus tracks.

    The covered region is :func:`subtree_for_tracks` — the union of each focus
    track's parent/daughter group. Coordinates come from :func:`lineage_layout`
    (``track_id -> (x, gen)``); the X extent spans the union members' X positions.

    The Y extent is in the SAME units :func:`build_lineage_tree_figure` draws:
    when ``time_spans`` (``track_id -> (t_start, t_end)``, e.g. from
    :func:`load_track_time_spans`) is supplied, Y spans the union's real
    timepoints (top ``t_start`` .. bottom ``t_end``); otherwise Y spans the
    generation rows (top ``gen`` to bottom ``gen + 0.8``, matching the figure's
    generation segments). Tracks missing from ``time_spans`` fall back to their
    generation row, mirroring the figure's ``_y_top_bottom``. A little padding is
    added on each side so the focused union isn't flush to the edge.

    Returns ``None`` when no focus track resolves to a position (empty
    ``track_ids`` or all ids absent from the graph), so the caller can fit the
    full tree instead.
    """
    positions = lineage_layout(graph)
    members = [n for n in subtree_for_tracks(graph, track_ids) if n in positions]
    if not members:
        return None

    spans = {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}

    def _y_top_bottom(node: int) -> tuple[float, float]:
        # Mirror build_lineage_tree_figure._y_top_bottom: real timepoints when a
        # span exists, otherwise the generation row (top=gen, bottom=gen+0.8).
        if node in spans:
            t0, t1 = spans[node]
            return float(t0), float(t1)
        gen = positions[node][1]
        return gen, gen + 0.8

    xs = [positions[n][0] for n in members]
    y_tops = [_y_top_bottom(n)[0] for n in members]
    y_bottoms = [_y_top_bottom(n)[1] for n in members]

    x_pad = 1.0
    # Pad Y proportionally to its scale: a small fraction of the spanned range
    # (timepoint axes span many units), with a small floor for tiny/zero spans.
    y_pad = max(0.6, 0.1 * (max(y_bottoms) - min(y_tops)))
    return (
        min(xs) - x_pad,
        max(xs) + x_pad,
        min(y_tops) - y_pad,
        max(y_bottoms) + y_pad,
    )


def exact_tracks_bounds(
    graph: dict[int, list[int]],
    track_ids: list[int],
    time_spans: dict[int, tuple[int, int]] | None = None,
) -> tuple[float, float, float, float] | None:
    """Axis bounds ``(x_min, x_max, y_min, y_max)`` around EXACTLY ``track_ids``.

    Unlike :func:`union_subtree_bounds`, this does NOT expand the set via
    :func:`subtree_for_tracks` — it frames precisely the passed track ids. The
    caller (a clicked node's parent+self+daughters group) already passes the exact
    set it wants framed; re-expanding it would pull a parent's OTHER daughter
    subtree into the frame and over-frame by a sibling generation (V5-REVIEW-MED2).

    Coordinates come from :func:`lineage_layout`; the Y extent is in timepoint
    units when ``time_spans`` is given (top ``t_start`` .. bottom ``t_end``), else
    the generation rows (top ``gen`` to bottom ``gen + 0.8``), matching
    :func:`build_lineage_tree_figure`. Returns ``None`` when no passed id resolves
    to a position (so the caller fits the full tree instead).
    """
    positions = lineage_layout(graph)
    members = [int(t) for t in track_ids if int(t) in positions]
    if not members:
        return None

    spans = {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}

    def _y_top_bottom(node: int) -> tuple[float, float]:
        if node in spans:
            t0, t1 = spans[node]
            return float(t0), float(t1)
        gen = positions[node][1]
        return gen, gen + 0.8

    xs = [positions[n][0] for n in members]
    y_tops = [_y_top_bottom(n)[0] for n in members]
    y_bottoms = [_y_top_bottom(n)[1] for n in members]

    x_pad = 1.0
    y_pad = max(0.6, 0.1 * (max(y_bottoms) - min(y_tops)))
    return (
        min(xs) - x_pad,
        max(xs) + x_pad,
        min(y_tops) - y_pad,
        max(y_bottoms) + y_pad,
    )


def _full_tree_bounds(
    positions: dict[int, tuple[float, float]],
    spans: dict[int, tuple[int, int]],
) -> tuple[float, float, float, float] | None:
    """Axis bounds ``(x_min, x_max, y_min, y_max)`` covering the whole tree.

    Mirrors :func:`union_subtree_bounds` over every node so an unfocused figure
    opens fitted to its overall extent (a sensible zoomed-out default) rather than
    an arbitrary crop. Y is timepoint units when ``spans`` is given, else
    generation rows. Returns ``None`` for an empty layout.
    """
    if not positions:
        return None

    def _y_top_bottom(node: int) -> tuple[float, float]:
        if node in spans:
            t0, t1 = spans[node]
            return float(t0), float(t1)
        gen = positions[node][1]
        return gen, gen + 0.8

    xs = [p[0] for p in positions.values()]
    y_tops = [_y_top_bottom(n)[0] for n in positions]
    y_bottoms = [_y_top_bottom(n)[1] for n in positions]

    x_pad = 1.0
    y_pad = max(0.6, 0.1 * (max(y_bottoms) - min(y_tops)))
    return (
        min(xs) - x_pad,
        max(xs) + x_pad,
        min(y_tops) - y_pad,
        max(y_bottoms) + y_pad,
    )


def _reverse_graph(graph: dict[int, list[int]]) -> tuple[dict[int, list[int]], list[int], set[int]]:
    """Return ``(parent -> [children], roots, all_nodes)`` for ``graph``.

    ``graph`` is ``{child: [parents]}``. Every id mentioned as a child or a parent
    is a node. A *root* is any node that has no parent inside ``graph`` (i.e. its
    parent list is empty/absent). Roots are sorted for a stable left-to-right
    forest order.
    """
    children: dict[int, list[int]] = {}
    nodes: set[int] = set()
    has_parent: set[int] = set()
    for child, parents in graph.items():
        c = int(child)
        nodes.add(c)
        plist = [int(p) for p in parents]
        for p in plist:
            nodes.add(p)
            children.setdefault(p, []).append(c)
            has_parent.add(c)
    roots = sorted(n for n in nodes if n not in has_parent)
    return children, roots, nodes


def lineage_layout(graph: dict[int, list[int]]) -> dict[int, tuple[float, float]]:
    """Compute a dendrogram layout: ``track_id -> (x, y)``.

    Mirrors the napari "export tree as SVG" tree layout, but works graph-only
    (``{child: [parents]}``) so it is unit-testable without plotly:

    - **X (horizontal)**: each leaf gets the next integer slot; an internal node
      is centered over the mean X of its children (so siblings spread out and a
      parent sits above the midpoint of its daughters). Multiple roots form a
      forest laid left to right.
    - **Y (vertical)**: generation depth — root = 0, each child = parent + 1 —
      so deeper generations sit lower (Y increases downward). Resolved by BFS from
      the roots; nodes not reachable from any root (cycles/orphans) fall back to a
      max-parent-depth fixpoint so every node still gets a position.

    The returned coordinates are in *grid units* (1 per leaf / 1 per generation);
    the figure builder scales them by fixed pixel spacings so the tree never
    compresses regardless of size.
    """
    children, roots, nodes = _reverse_graph(graph)

    x_positions: dict[int, float] = {}
    leaf_counter = [0.0]
    visiting: set[int] = set()

    def _assign_x(node: int) -> float:
        if node in x_positions:
            return x_positions[node]
        kids = sorted(children.get(node, []))
        # Guard against cycles: a node already on the current DFS path is treated
        # as a leaf so recursion terminates.
        kids = [k for k in kids if k not in visiting]
        if not kids:
            x = leaf_counter[0]
            leaf_counter[0] += 1.0
            x_positions[node] = x
            return x
        visiting.add(node)
        child_xs = [_assign_x(k) for k in kids]
        visiting.discard(node)
        x = sum(child_xs) / len(child_xs)
        x_positions[node] = x
        return x

    for root in roots:
        _assign_x(root)
    # Orphan nodes never reached from a root (e.g. pure cycles) still get a slot.
    for node in sorted(nodes):
        if node not in x_positions:
            _assign_x(node)

    # Generation depth via BFS from the roots (root = 0, child = parent + 1).
    depth: dict[int, int] = dict.fromkeys(roots, 0)
    queue = list(roots)
    while queue:
        node = queue.pop(0)
        for child in sorted(children.get(node, [])):
            if child not in depth:
                depth[child] = depth[node] + 1
                queue.append(child)
    # Any node not reached from a root: resolve to deepest-known-parent + 1.
    remaining = [n for n in nodes if n not in depth]
    for _ in range(len(remaining) + 1):
        changed = False
        for node in remaining:
            parents = [int(p) for p in graph.get(node, [])]
            known = [depth[p] for p in parents if p in depth]
            new_depth = max(known) + 1 if known else 0
            if depth.get(node) != new_depth:
                depth[node] = new_depth
                changed = True
        if not changed:
            break

    return {node: (x_positions[node], float(depth.get(node, 0))) for node in nodes}


def _figure_size(positions: dict[int, tuple[float, float]]) -> tuple[int, int]:
    """Pixel ``(width, height)`` for ``positions`` using fixed per-grid spacing.

    Width grows with the X grid span (number of leaves) and height with the
    generation span, so a large tree extends rather than compresses; the app
    scrolls both axes.
    """
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    x_span = (max(xs) - min(xs)) if xs else 0.0
    y_span = (max(ys) - min(ys)) if ys else 0.0
    width = int(round(x_span * _X_SPACING + 2 * _PAD_X))
    height = int(round(y_span * _Y_SPACING + 2 * _PAD_Y))
    # Small floors only guard a degenerate single-node tree from collapsing; the
    # spacing terms (not the floor) drive sizing for any real tree so width/height
    # grow monotonically with leaf/generation count.
    return max(width, 240), max(height, 200)


def _scale_bounds_y(
    bounds: tuple[float, float, float, float] | None,
    factor: float,
) -> tuple[float, float, float, float] | None:
    """Scale the Y components of axis ``bounds`` by ``factor`` (F54).

    ``bounds`` is ``(x_min, x_max, y_min, y_max)``; only the Y pair is rescaled so
    a timepoint-unit focus/union/full-tree box reframes correctly when the Y axis
    is shown in minutes/hours (``timepoint * interval`` / ``/60`` for hours). The X
    components (layout grid units) are untouched. ``None`` passes through.
    """
    if bounds is None:
        return None
    x_min, x_max, y_min, y_max = bounds
    return (x_min, x_max, y_min * factor, y_max * factor)


def _time_unit_scale(x_time_unit: str, x_time_interval_min: float | None) -> tuple[float, str | None]:
    """Return ``(y_factor, axis_title)`` for the lineage Y time unit (F54).

    The drawn Y axis is in *timepoint* units; this maps the requested unit to a
    multiplicative factor on those timepoints and the axis label:

    - ``"minutes"`` (with an interval): ``timepoint * interval`` → "Time (min)".
    - ``"hours"`` (with an interval): ``timepoint * interval / 60`` → "Time (h)".
    - ``"frames"`` (or no usable interval): factor ``1.0`` and ``None`` title, so
      the caller keeps the default "Timepoint"/"Generation" label and behavior.

    A missing/non-positive ``x_time_interval_min`` falls back to frames regardless
    of ``x_time_unit`` (no interval means no real-time scaling is possible).
    """
    if x_time_unit not in ("minutes", "hours") or not x_time_interval_min:
        return 1.0, None
    interval = float(x_time_interval_min)
    if x_time_unit == "hours":
        return interval / 60.0, "Time (h)"
    return interval, "Time (min)"


def build_lineage_tree_figure(
    graph: dict[int, list[int]],
    highlight: list[int] | None = None,
    title: str | None = None,
    time_spans: dict[int, tuple[int, int]] | None = None,
    focus_track: int | None = None,
    focus_tracks: list[int] | None = None,
    uirevision: str | None = None,
    volumes: dict[int, float] | None = None,
    conservation: dict[int, float] | None = None,
    predivision_volumes: dict[int, float] | None = None,
    x_time_unit: str = "frames",
    x_time_interval_min: float | None = None,
    fit_focus: bool = True,
    fill: bool = False,
    path_tracks: list[int] | None = None,
):
    """Build an interactive dendrogram (Plotly) matching the napari SVG export.

    Layout comes from :func:`lineage_layout` (``track_id -> (x, gen)``). Each
    track is drawn as a **vertical segment** running down the Y axis; when
    ``time_spans`` (``track_id -> (t_start, t_end)``, e.g. from
    :func:`load_track_time_spans`) is supplied, the segment spans the track's real
    timepoints and the Y axis is *timepoint* (matching the napari "export tree as
    SVG" style); otherwise it spans one generation row and the Y axis is
    *generation*. Division edges connect a parent's bottom to each daughter's top
    via a horizontal connector plus a vertical drop, exactly like the napari
    dendrogram.

    Interactivity:

    - **Clickable / lasso-selectable nodes**: a marker is emitted at the top of
      every track segment with ``customdata[0] = track_id`` (the SAME track_id
      domain as the merged DuckDB table — the JSON ``tracks`` dict is keyed by
      ``track_id``), and ``dragmode`` is ``"lasso"`` with box+lasso modebar
      buttons, so ``selectedData`` maps straight to track ids that have rows.
    - **Never compresses**: the figure ``width``/``height`` grow with the
      node/generation count (fixed per-track / per-generation pixel spacing) so
      huge trees stay readable inside the app's scroll container.

    ``highlight`` (e.g. :func:`parent_daughter_group`) recolors a track group in
    an accent color. ``focus_track``, when set, zooms the view to that track's
    parent/daughter subtree by setting the X/Y axis ranges to
    :func:`lineage_subtree_bounds` (passing the same ``time_spans`` so the Y
    range is in the axis's own units — timepoints when spans are given,
    generations otherwise); the full tree is still drawn — just zoomed; an absent
    focus track is ignored.

    ``focus_tracks`` is the SET-valued default for the filtered track view: when
    non-empty it (a) highlights EXACTLY those tracks (merged with any explicit
    ``highlight``) and (b) opens the view ZOOMED to :func:`union_subtree_bounds`
    over EXACTLY that set so only the passed tracks are framed (fitted). The
    caller passes the precise set it wants framed (e.g. a clicked node's
    parent+self+daughters), so this does NOT re-expand it via
    :func:`subtree_for_tracks` — re-expanding would pull a parent's OTHER daughter
    subtree into the frame and over-frame by a sibling generation (V5-REVIEW-MED2).
    When ``focus_tracks`` is empty/absent (and no single ``focus_track`` is set),
    the figure opens fitted to the FULL tree's overall bounds — a sensible
    zoomed-out default, not an arbitrary crop. An explicit single ``focus_track``
    takes precedence over ``focus_tracks``.

    ``volumes`` (F50, ``track_id -> volume_um3``) adds each node's nuclear volume
    to its ``customdata`` and hovertemplate ("volume=… µm³"); nodes without a
    volume show only the track id (no ``volume=None`` text). ``conservation`` (F51,
    ``parent_track_id -> ratio``) ALSO shows "vol conservation (D1+D2)/P = {ratio}"
    in a division/parent node's hover. ``predivision_volumes`` (F59,
    ``parent_track_id -> volume_um3``, from
    :meth:`bfs2.analytics.track_data.TrackDataStore.parent_predivision_volumes`)
    shows "volume before division = … µm³" on a dividing parent node — the
    parent's volume at its LAST timepoint, just before it splits. ``customdata[0]``
    stays ``track_id`` (the selection contract). Node markers render in
    ``"markers+text"`` mode with the track id as a small persistent label (F55) so
    ids read without hovering.

    ``x_time_unit`` ("frames"/"minutes"/"hours", default "frames") + the
    ``x_time_interval_min`` minutes-per-frame scale the timepoint-based Y axis
    (F54): "minutes" → ``timepoint * interval`` labelled "Time (min)"; "hours" →
    ``timepoint * interval / 60`` labelled "Time (h)"; "frames" (or no interval)
    keeps the timepoint/generation behavior. The focus/union/full-tree bounds are
    scaled by the same factor so focus zoom still frames correctly.

    ``fit_focus`` (F58, default ``True``) controls whether the figure forces the
    explicit ``xaxis``/``yaxis`` range to the focus/fit bounds. When ``True`` the
    fitted ranges are pinned (current behavior — used on a GENUINE focus change:
    scene change, a node-click selection, or "Reset zoom"). When ``False`` NO
    explicit range is set, so ``uirevision`` and autorange govern the view and the
    user can freely pan/zoom out across incidental reruns (the app passes
    ``fit_focus=False`` then). ``uirevision`` is set either way.

    ``path_tracks`` (the full-tree view's clicked track plus its ancestry back to
    the root, :func:`lineage_ancestors`) draws those tracks' bars and the
    connectors between them as a thicker accent overlay and enlarges their node
    markers, so the clicked cell's path to its founder stands out inside the
    highlighted tree. Ids without a position are ignored.

    Returns a ``plotly.graph_objects.Figure`` (plotly imported lazily); an empty
    graph yields an annotated placeholder figure.
    """
    import plotly.graph_objects as go

    focus_set = [int(t) for t in (focus_tracks or [])]
    # The focused set is highlighted in the accent color alongside any explicit
    # highlight, so the filtered tracks stand out within the framed view. The
    # caller passes the EXACT set to frame/highlight (e.g. a clicked node's
    # parent+self+daughters); do NOT re-expand it via subtree_for_tracks here, or
    # a sibling generation gets pulled into both the highlight and the bounds.
    highlight_set = {int(t) for t in (highlight or [])} | set(focus_set)

    if not graph:
        fig = go.Figure()
        fig.add_annotation(
            text="No lineage data for the current selection.",
            showarrow=False,
            font={"size": 15, "color": "#e6e8ee"},
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#161a23",
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        return fig

    positions = lineage_layout(graph)
    spans = {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}
    vol_map = {int(k): float(v) for k, v in (volumes or {}).items()}
    cons_map = {int(k): float(v) for k, v in (conservation or {}).items()}
    predivision_map = {int(k): float(v) for k, v in (predivision_volumes or {}).items()}
    # parent -> [daughter track ids], so conservation tooltips can name the REAL
    # daughters (not a generic "D1+D2") and the parent-END markers below know each
    # dividing parent.
    children, _children_roots, _children_nodes = _reverse_graph(graph)

    def _cons_label(n: int) -> str | None:
        """``vol conservation (T<d1>+T<d2>)/T<parent> = <ratio>`` for a dividing parent."""
        if n not in cons_map:
            return None
        ds = sorted(children.get(n, []))
        daughters = "+".join(f"T{d}" for d in ds) if ds else "D"
        return f"vol conservation ({daughters})/T{n} = {cons_map[n]:g}"

    # F54: scale the timepoint-based Y by the selected time unit and relabel.
    y_factor, y_unit_title = _time_unit_scale(x_time_unit, x_time_interval_min)

    def _y_top_bottom(node: int, gen: float) -> tuple[float, float]:
        """Return the (top, bottom) Y of a track's vertical segment.

        With real time spans, top=t_start and bottom=t_end scaled by the F54 time
        factor (Y is timepoint/minutes/hours). Else the segment spans its
        generation row (top=gen, bottom=gen+0.8) so every track still reads as a
        visible vertical bar (generation rows are not time-scaled).
        """
        if node in spans:
            t0, t1 = spans[node]
            return float(t0) * y_factor, float(t1) * y_factor
        return gen, gen + 0.8

    # Time-unit label only applies to the timepoint axis (spans); generation rows
    # keep "Generation" regardless of the requested unit.
    if spans:
        y_axis_title = y_unit_title if y_unit_title else "Timepoint"
    else:
        y_axis_title = "Generation"

    # Track segments (vertical bars). One trace, segments separated by None.
    seg_x: list[float | None] = []
    seg_y: list[float | None] = []
    for node, (x, gen) in positions.items():
        top, bottom = _y_top_bottom(node, gen)
        seg_x.extend([x, x, None])
        seg_y.extend([top, bottom, None])

    # Division edges: parent bottom -> horizontal connector at parent bottom ->
    # vertical drop to each daughter's top (the napari dendrogram connector).
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for child, parents in graph.items():
        c = int(child)
        if c not in positions:
            continue
        cx, cgen = positions[c]
        c_top, _ = _y_top_bottom(c, cgen)
        for parent in parents:
            p = int(parent)
            if p not in positions:
                continue
            px, pgen = positions[p]
            _, p_bottom = _y_top_bottom(p, pgen)
            # Horizontal connector at the parent's bottom, then drop to the child.
            edge_x.extend([px, cx, cx, None])
            edge_y.extend([p_bottom, p_bottom, c_top, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"color": "#888", "width": 1, "dash": "dot"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=seg_x,
            y=seg_y,
            mode="lines",
            line={"color": "#5b8def", "width": 3},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Full-tree view: the clicked track's ancestry path (bars + the connectors
    # between path members) as a thicker accent overlay above the base tree.
    path_set = {int(t) for t in (path_tracks or [])} & positions.keys()
    if path_set:
        path_x: list[float | None] = []
        path_y: list[float | None] = []
        for node in sorted(path_set):
            x, gen = positions[node]
            top, bottom = _y_top_bottom(node, gen)
            path_x.extend([x, x, None])
            path_y.extend([top, bottom, None])
            for parent in graph.get(node, []):
                p = int(parent)
                if p in path_set:
                    px, pgen = positions[p]
                    _, p_bottom = _y_top_bottom(p, pgen)
                    path_x.extend([px, x, x, None])
                    path_y.extend([p_bottom, p_bottom, top, None])
        fig.add_trace(
            go.Scatter(
                x=path_x,
                y=path_y,
                mode="lines",
                line={"color": "#f5a623", "width": 5},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Node markers at each segment top: customdata[0] MUST be the track id
    # (the selection contract — same domain as the merged DuckDB table).
    # customdata[1] carries the per-track volume (F50) or None when unknown.
    # Hover text is built per-node so volume/conservation only appear when known
    # (a node without a volume shows just the track id — no "volume=None" text).
    node_ids = sorted(positions.keys())
    node_x = [positions[n][0] for n in node_ids]
    node_y = [_y_top_bottom(n, positions[n][1])[0] for n in node_ids]
    colors = ["#f5a623" if n in highlight_set else "#5b8def" for n in node_ids]

    node_customdata: list[list] = []
    node_hovertext: list[str] = []
    for n in node_ids:
        vol = vol_map.get(n)
        node_customdata.append([n, vol])
        parts = [f"Track {n}"]
        if n in spans:
            parts.append(f"timepoint = {spans[n][0]}")
        if vol is not None:
            parts.append(f"volume={vol:g} µm³")
        if n in predivision_map:
            parts.append(f"volume before division = {predivision_map[n]:g} µm³")
        cons_line = _cons_label(n)
        if cons_line:
            parts.append(cons_line)
        node_hovertext.append("<br>".join(parts))

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            # F55: render the track id as a persistent visible label, not just on
            # hover, so ids read without mousing over.
            mode="markers+text",
            marker={
                "color": colors,
                "size": [16 if n in path_set else 12 for n in node_ids] if path_set else 12,
                "line": {"color": "#0f1117", "width": 1},
            },
            text=[str(n) for n in node_ids],
            textposition="top center",
            textfont={"size": 9, "color": "#e6e8ee"},
            customdata=node_customdata,
            hovertext=node_hovertext,
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
        )
    )

    # Parent-END node markers (diamonds) at each DIVIDING parent's LAST timepoint, so
    # the volume RIGHT BEFORE division is hoverable as a point (the top node sits at
    # the track's FIRST timepoint). customdata[0] stays the track id (click contract).
    end_ids = sorted({p for p in (set(cons_map) | set(predivision_map)) if p in positions and p in spans})
    if end_ids:
        end_customdata: list[list] = []
        end_hovertext: list[str] = []
        for p in end_ids:
            end_customdata.append([p, predivision_map.get(p)])
            parts = [f"Track {p}", f"timepoint = {spans[p][1]}"]
            if p in predivision_map:
                parts.append(f"volume before division = {predivision_map[p]:g} µm³")
            cons_line = _cons_label(p)
            if cons_line:
                parts.append(cons_line)
            end_hovertext.append("<br>".join(parts))
        fig.add_trace(
            go.Scatter(
                x=[positions[p][0] for p in end_ids],
                y=[_y_top_bottom(p, positions[p][1])[1] for p in end_ids],
                mode="markers",
                marker={
                    "color": ["#f5a623" if p in highlight_set else "#5b8def" for p in end_ids],
                    "size": 10,
                    "symbol": "diamond",
                    "line": {"color": "#0f1117", "width": 1},
                },
                customdata=end_customdata,
                hovertext=end_hovertext,
                hovertemplate="%{hovertext}<extra></extra>",
                showlegend=False,
            )
        )

    width, height = _figure_size(positions)

    xaxis: dict = {"visible": False, "zeroline": False}
    # Y increases downward (deeper generations / later timepoints lower).
    yaxis: dict = {"title": y_axis_title, "autorange": "reversed", "zeroline": False, "gridcolor": "#2a2f3a"}

    # Pin the visible window by setting the axis ranges. The full tree is always
    # drawn; only the framed window changes. Precedence: an explicit single
    # focus_track (F28) > a focus_tracks set (the filtered view, framed EXACTLY)
    # > the full tree's overall bounds (fitted zoomed-out default). The same
    # time_spans the figure uses are passed so the Y bounds match the drawn axis
    # units (timepoint axis vs generation axis), then scaled by the F54 factor so
    # the frame matches the minutes/hours Y axis.
    #
    # F58: only force the explicit ranges on a GENUINE focus change (fit_focus).
    # On incidental reruns the app passes fit_focus=False so NO explicit range is
    # set — uirevision + autorange then govern the view and the user can freely
    # zoom out without it snapping back.
    if fit_focus:
        if focus_track is not None:
            bounds = lineage_subtree_bounds(graph, focus_track, time_spans=time_spans)
        elif focus_set:
            # Frame EXACTLY the passed set — the caller already supplies the precise
            # group (parent+self+daughters), so re-expanding via subtree_for_tracks
            # would over-frame by a sibling generation (V5-REVIEW-MED2).
            bounds = exact_tracks_bounds(graph, focus_set, time_spans=time_spans)
        else:
            bounds = _full_tree_bounds(positions, spans)

        bounds = _scale_bounds_y(bounds, y_factor)

        if bounds is not None:
            x_min, x_max, y_min, y_max = bounds
            xaxis["range"] = [x_min, x_max]
            # Y is drawn reversed; an explicit [high, low] range keeps later
            # timepoints / deeper generations lower while framing the window.
            yaxis.pop("autorange", None)
            yaxis["range"] = [y_max, y_min]

    # F64: when FOCUSED on a subtree (a track filter / clicked node), autosize the
    # figure to its container so the framed subtree FILLS the viewport (a self-sized
    # figure is huge for a dense tree, so the focus range would just span the off-
    # screen width and the subtree stays a sliver). With NO focus the figure keeps its
    # node-count-sized width/height so a dense 2000+ track tree scrolls uncompressed.
    size_kwargs: dict[str, object] = {"autosize": True} if fill else {"width": width, "height": height}
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161a23",
        font={"color": "#e6e8ee", "family": "Inter, system-ui, sans-serif", "size": 13},
        margin={"l": 56, "r": 24, "t": 48 if title else 24, "b": 32},
        title=title,
        **size_kwargs,
        xaxis=xaxis,
        yaxis=yaxis,
        # uirevision keeps the user's manual scroll-zoom across incidental reruns
        # (filter/panel changes) — only a CHANGED uirevision (new scene, or a
        # "Reset zoom" token) re-applies the fitted axis ranges above (M2).
        uirevision=uirevision,
        # Lasso by default; keep both box+lasso so selectedData -> track ids works
        # for either gesture (F20). Click selection also emits customdata[0].
        dragmode="lasso",
        clickmode="event+select",
    )
    return fig
