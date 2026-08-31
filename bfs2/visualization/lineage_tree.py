"""Matplotlib-based lineage tree widget with clickable nodes and SVG export.

Renders lineage trees from napari Tracks layer graph data. Nodes are
clickable to select the corresponding track in the viewer. Survives
Qt undocking (unlike vispy-based arboretum).

All Qt and matplotlib imports are deferred to avoid triggering Qt binding
resolution before napari sets up its environment.
"""

from __future__ import annotations

import functools
import html
import math
import os
import re
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Pure-Python graph helpers (no Qt/matplotlib dependency)
# ---------------------------------------------------------------------------


def _build_reverse_graph(graph: dict[int, list[int]]) -> tuple[list[int], dict[int, list[int]]]:
    """Build parent->children mapping and find root nodes."""
    reverse: dict[int, list[int]] = {}
    for child, parents in graph.items():
        for parent in parents if isinstance(parents, list) else [parents]:
            reverse.setdefault(parent, []).append(child)
    roots = sorted(p for p in reverse if p not in graph)
    return roots, reverse


def _find_root(graph: dict[int, list[int]], track_id: int) -> int:
    """Walk up parent links to find the root of the tree containing track_id."""
    visited: set[int] = set()
    current = track_id
    while current in graph and current not in visited:
        visited.add(current)
        parents = graph[current]
        current = parents[0] if isinstance(parents, list) else parents
    return current


def _get_all_roots(graph: dict[int, list[int]]) -> list[int]:
    """Find all root track IDs in the graph."""
    roots, _ = _build_reverse_graph(graph)
    return roots


def _collect_subtree(reverse_graph: dict[int, list[int]], root: int) -> list[int]:
    """BFS from root, return all track IDs in the subtree."""
    result: list[int] = []
    queue = [root]
    visited: set[int] = set()
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        result.append(node)
        if node in reverse_graph:
            queue.extend(sorted(reverse_graph[node]))
    return result


def layout_tree(
    graph: dict[int, list[int]],
    track_data: np.ndarray,
    root: int,
) -> tuple[dict[int, tuple[float, float, float, float]], list[tuple[int, int]]]:
    """Compute positions for nodes in a lineage tree.

    Returns
    -------
    nodes : dict[int, (x_center, t_start, t_end, generation)]
    edges : list[(parent_id, child_id)]
    """
    _, reverse_graph = _build_reverse_graph(graph)
    subtree_ids = _collect_subtree(reverse_graph, root)

    track_times: dict[int, tuple[int, int]] = {}
    for tid in subtree_ids:
        mask = track_data[:, 0].astype(int) == tid
        if np.any(mask):
            times = track_data[mask, 1]
            track_times[tid] = (int(np.min(times)), int(np.max(times)))
        else:
            track_times[tid] = (0, 0)

    x_positions: dict[int, float] = {}
    leaf_counter = [0]

    def _assign_x(node_id: int) -> float:
        children = sorted(reverse_graph.get(node_id, []))
        children_in_tree = [c for c in children if c in track_times]
        if not children_in_tree:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            x_positions[node_id] = x
            return x
        child_xs = [_assign_x(c) for c in children_in_tree]
        x = sum(child_xs) / len(child_xs)
        x_positions[node_id] = x
        return x

    _assign_x(root)

    generations: dict[int, int] = {root: 0}
    queue = [root]
    while queue:
        node = queue.pop(0)
        for child in sorted(reverse_graph.get(node, [])):
            if child in track_times and child not in generations:
                generations[child] = generations[node] + 1
                queue.append(child)

    nodes: dict[int, tuple[float, float, float, float]] = {}
    for tid in subtree_ids:
        if tid in x_positions and tid in track_times:
            t_start, t_end = track_times[tid]
            nodes[tid] = (x_positions[tid], t_start, t_end, generations.get(tid, 0))

    edges = []
    for tid in subtree_ids:
        for child in sorted(reverse_graph.get(tid, [])):
            if child in nodes:
                edges.append((tid, child))

    return nodes, edges


def load_track_volumes(
    json_path: str,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[int, float]:
    """Load mean volume (um^3) per track from tracking_data.json.

    Parameters
    ----------
    json_path : str
        Path to tracking_data.json.
    voxel_size : tuple
        (Z, Y, X) voxel dimensions in microns.

    Returns
    -------
    volumes : dict[int, float]
        Mean volume in um^3 per track_id.
    """
    # Return a fresh dict each call (values are immutable floats) so callers
    # can't mutate the cached parse. show_tree/export reparse the same JSON
    # every time a tree is drawn; the cache collapses that to one parse.
    return dict(_load_track_volumes_cached(json_path, tuple(voxel_size)))


@functools.lru_cache(maxsize=16)
def _load_track_volumes_cached(
    json_path: str,
    voxel_size: tuple[float, float, float],
) -> dict[int, float]:
    """Parse + cache mean volume (um^3) per track for ``json_path``/``voxel_size``."""
    import json

    if not os.path.exists(json_path):
        return {}

    try:
        with open(json_path) as fh:
            data = json.load(fh)
    except Exception:
        return {}

    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]  # um^3 per voxel
    volumes: dict[int, float] = {}
    for tid_str, nuclei in data.get("tracks", {}).items():
        # Prefer volume_um3 if present (new format), fall back to area * voxel_vol
        vols = [n.get("volume_um3", 0) for n in nuclei if n.get("volume_um3", 0) > 0]
        if vols:
            volumes[int(tid_str)] = float(np.mean(vols))
        else:
            areas = [n.get("area", 0) for n in nuclei if n.get("area", 0) > 0]
            if areas:
                volumes[int(tid_str)] = float(np.mean(areas)) * voxel_vol

    return volumes


# ---------------------------------------------------------------------------
# SVG export (no Qt dependency)
# ---------------------------------------------------------------------------


# A "soft" flag that thickens a track bar WITHOUT drawing a QC badge — this is the
# legacy small-volume styling, kept distinct so the default render path stays
# byte-for-byte identical to before the labels/colors/flags args existed.
_SMALL_VOLUME_FLAG = "small_volume"

# Auto-sizing geometry (used when a caller does not pass explicit width/height).
# Each distinct leaf x-position needs enough horizontal room for a marker + a short
# label without colliding with its neighbour; each timepoint/generation row needs a
# little vertical room. The canvas grows with the tree so hundreds/thousands of
# leaves no longer collapse onto each other, capped so an enormous tree stays a
# finite (if large) document rather than truncating nodes.
_AUTO_X_PITCH = 28  # px per distinct leaf x-position
_AUTO_Y_PITCH = 14  # px per timepoint/generation row
_AUTO_MIN_WIDTH = 800
_AUTO_MIN_HEIGHT = 600
_AUTO_MAX_WIDTH = 60000
_AUTO_MAX_HEIGHT = 40000
# Margins mirror _emit_tree_svg so the per-leaf pitch maps onto plot width 1:1.
_AUTO_MARGIN_X = 120  # margin_left (80) + margin_right (40)
_AUTO_MARGIN_Y = 70  # margin_top (40) + margin_bottom (30)


def _auto_svg_size(nodes: dict[int, tuple[float, float, float, float]]) -> tuple[int, int]:
    """Compute an SVG canvas size that gives the laid-out tree legible spacing.

    ``nodes`` is ``{track_id: (x_center, t_start, t_end, generation)}`` — the shape
    :func:`layout_tree` / :func:`render_lineage_qc_svg` produce. Width scales with the
    number of *distinct* leaf x-positions (so each leaf bar gets ~``_AUTO_X_PITCH`` px
    of horizontal room and labels/markers don't overlap); height scales with the
    timepoint span (``t_end - t_start`` across all nodes), falling back to the
    generation count when every span is degenerate.

    The result is clamped to ``[_AUTO_MIN_*, _AUTO_MAX_*]`` so a tiny tree still gets a
    sensible default and an enormous one stays a finite document (a large canvas, never
    a truncated/overlapping one). Pure function — no Qt/SVG side effects.
    """
    if not nodes:
        return _AUTO_MIN_WIDTH, _AUTO_MIN_HEIGHT

    n_x = len({round(n[0], 6) for n in nodes.values()})

    t_lo = min(n[1] for n in nodes.values())
    t_hi = max(n[2] for n in nodes.values())
    t_span = t_hi - t_lo
    if t_span <= 0:
        # Degenerate spans (e.g. all generation-row fallbacks) — size by generations.
        gens = {round(n[3], 6) for n in nodes.values()}
        t_span = max(len(gens) - 1, 1)

    width = _AUTO_MARGIN_X + n_x * _AUTO_X_PITCH
    height = _AUTO_MARGIN_Y + int(math.ceil(t_span)) * _AUTO_Y_PITCH

    width = min(max(width, _AUTO_MIN_WIDTH), _AUTO_MAX_WIDTH)
    height = min(max(height, _AUTO_MIN_HEIGHT), _AUTO_MAX_HEIGHT)
    return width, height


# Safe color values: #hex (3/4/6/8 digit), hsl()/hsla()/rgb()/rgba() functions, or a
# bare CSS color word (letters only). Anything else (e.g. a string carrying `"` or `>`
# that would break out of the attribute) falls back to the computed default hue so a
# caller-supplied colour can never inject markup into the SVG.
_SAFE_COLOR_RE = re.compile(
    r"^(?:#[0-9a-fA-F]{3,8}"
    r"|(?:hsl|hsla|rgb|rgba)\([0-9.,%\s/]+\)"
    r"|[a-zA-Z]+)$"
)


def _safe_svg_color(value: str | None, default: str) -> str:
    """Return ``value`` if it is a safe CSS colour, else ``default``.

    Guards against SVG attribute injection from caller-supplied colour dicts: only
    ``#hex``, ``hsl()/hsla()/rgb()/rgba()`` functions, or a bare CSS colour word are
    accepted; anything else falls back to the computed default hue.
    """
    if value is not None and _SAFE_COLOR_RE.match(value.strip()):
        return value.strip()
    return default


def _emit_tree_svg(
    nodes: dict[int, tuple[float, float, float, float]],
    edges: list[tuple[int, int]],
    *,
    labels: dict[int, str] | None = None,
    colors: dict[int, str] | None = None,
    flags: dict[int, str] | None = None,
    width: int = 800,
    height: int = 600,
    title: str = "Lineage Tree",
) -> str:
    """Draw a laid-out lineage tree to an SVG string (shared drawing primitives).

    ``nodes`` is ``{track_id: (x_center, t_start, t_end, generation)}`` and
    ``edges`` is ``[(parent_id, child_id)]`` — the exact shape :func:`layout_tree`
    returns. This is the pure drawing half of :func:`render_tree_svg` (layout is
    computed by the caller) so the analytics side can supply its own layout via
    :func:`bfs2.analytics.lineage_svg.render_lineage_qc_svg`.

    Per-track overrides (all optional; ``None`` reproduces the legacy default):

    - ``colors[tid]`` — track-bar stroke colour (and label fill). Falls back to the
      legacy hue ``hsl((tid*37)%360, 70%, 45%)``.
    - ``labels[tid]`` — track-bar text label. Falls back to ``str(tid)``.
    - ``flags[tid]`` — a non-empty marker string. Any flagged track is thickened
      (stroke-width 4); every flag EXCEPT the legacy ``"small_volume"`` also gets a
      small red QC badge (a hollow circle) at the bar's top. ``"small_volume"`` is a
      *soft* flag — thick stroke, no badge — so it matches the legacy output.

    Returns the SVG document string, or ``""`` for an empty ``nodes``.
    """
    if not nodes:
        return ""

    labels = labels or {}
    colors = colors or {}
    flags = flags or {}

    xs = [n[0] for n in nodes.values()]
    ts = [n[1] for n in nodes.values()] + [n[2] for n in nodes.values()]
    x_min, x_max = min(xs), max(xs)
    t_min, t_max = min(ts), max(ts)

    margin_left = 80  # Extra space for Y axis labels
    margin_right = 40
    margin_top = 40
    margin_bottom = 30
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    def _scale_x(x: float) -> float:
        if x_max == x_min:
            return margin_left + plot_w / 2
        return margin_left + (x - x_min) / (x_max - x_min) * plot_w

    def _scale_t(t: float) -> float:
        if t_max == t_min:
            return margin_top + plot_h / 2
        return margin_top + (t - t_min) / (t_max - t_min) * plot_h

    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    lines.append(f'<rect width="{width}" height="{height}" fill="white"/>')

    # Y axis: timepoint tick marks
    t_range = t_max - t_min
    if t_range > 0:
        step = max(1, int(math.ceil(t_range / 10)))
        for t_val in range(int(t_min), int(t_max) + 1, step):
            sy = _scale_t(t_val)
            lines.append(
                f'<line x1="{margin_left - 5}" y1="{sy:.1f}" '
                f'x2="{margin_left}" y2="{sy:.1f}" stroke="#999" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{margin_left - 8}" y="{sy + 3:.1f}" '
                f'text-anchor="end" font-size="9" fill="#666">T{t_val}</text>'
            )
    # Y axis label
    lines.append(
        f'<text x="12" y="{margin_top + plot_h // 2}" '
        f'text-anchor="middle" font-size="11" fill="#666" '
        f'transform="rotate(-90, 12, {margin_top + plot_h // 2})">Timepoint</text>'
    )

    # Track bars with per-node colour / label / flag styling.
    for tid, (x, t_start, t_end, _gen) in nodes.items():
        sx = _scale_x(x)
        sy1 = _scale_t(t_start)
        sy2 = _scale_t(t_end)
        flag = flags.get(tid)
        color = _safe_svg_color(colors.get(tid), f"hsl({(tid * 37) % 360}, 70%, 45%)")
        lw = 4 if flag else 3
        lines.append(
            f'<line x1="{sx:.1f}" y1="{sy1:.1f}" x2="{sx:.1f}" y2="{sy2:.1f}" stroke="{color}" stroke-width="{lw}"/>'
        )
        # QC badge: a hollow red circle at the bar top for any flag other than the
        # legacy soft small-volume flag (which thickens only — no badge).
        if flag and flag != _SMALL_VOLUME_FLAG:
            lines.append(f'<circle cx="{sx:.1f}" cy="{sy1:.1f}" r="5" fill="none" stroke="#d00" stroke-width="2"/>')
        label = html.escape(labels.get(tid, str(tid)))
        lines.append(f'<text x="{sx + 4:.1f}" y="{sy1 - 4:.1f}" font-size="9" fill="{color}">{label}</text>')

    # Edges
    for parent_id, child_id in edges:
        if parent_id in nodes and child_id in nodes:
            px, _, pt_end, _ = nodes[parent_id]
            cx, ct_start, _, _ = nodes[child_id]
            sx_p = _scale_x(px)
            sx_c = _scale_x(cx)
            sy_branch = _scale_t(pt_end)
            sy_child = _scale_t(ct_start)
            lines.append(
                f'<line x1="{sx_p:.1f}" y1="{sy_branch:.1f}" '
                f'x2="{sx_c:.1f}" y2="{sy_branch:.1f}" '
                f'stroke="#888" stroke-width="1" stroke-dasharray="4,2"/>'
            )
            if abs(sy_child - sy_branch) > 1:
                lines.append(
                    f'<line x1="{sx_c:.1f}" y1="{sy_branch:.1f}" '
                    f'x2="{sx_c:.1f}" y2="{sy_child:.1f}" '
                    f'stroke="#888" stroke-width="1" stroke-dasharray="4,2"/>'
                )

    # Title
    lines.append(
        f'<text x="{width // 2}" y="20" text-anchor="middle" font-size="14" font-weight="bold">'
        f"{html.escape(title)}</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_tree_svg(
    graph: dict[int, list[int]],
    track_data: np.ndarray,
    root: int,
    volumes: dict[int, float] | None = None,
    width: int = 800,
    height: int = 600,
    *,
    labels: dict[int, str] | None = None,
    colors: dict[int, str] | None = None,
    flags: dict[int, str] | None = None,
) -> str:
    """Render a single lineage tree as an SVG string with timepoint Y axis.

    Layout is computed from ``graph`` + ``track_data`` (the napari Tracks ndarray)
    via :func:`layout_tree`, then drawn by :func:`_emit_tree_svg`.

    With no ``labels``/``colors``/``flags`` the output is byte-for-byte identical to
    the legacy renderer: each bar is coloured by ``volumes`` (red + thick when below
    the ``200 µm³`` over-segmentation threshold, otherwise the per-track hue) and
    labelled ``"{tid} ({vol}µm³)"`` when a volume is known. Supplying any of the
    three dicts overrides that per track (e.g. the lineage QC export colours by
    predicted class and badges by failure mode); a track absent from a supplied dict
    falls back to the legacy default for that aspect.
    """
    nodes, edges = layout_tree(graph, track_data, root)
    if not nodes:
        return ""

    # Build the legacy volume-driven defaults, then let explicit args override.
    small_vol_threshold = 200.0  # um^3 — flag potential over-segmentation
    default_colors: dict[int, str] = {}
    default_labels: dict[int, str] = {}
    default_flags: dict[int, str] = {}
    for tid in nodes:
        vol = volumes.get(tid) if volumes else None
        is_small = vol is not None and vol < small_vol_threshold
        if is_small:
            default_colors[tid] = "hsl(0, 80%, 50%)"
            default_flags[tid] = _SMALL_VOLUME_FLAG
        label = str(tid)
        if vol is not None:
            label += f" ({vol:.0f}µm³)"
        default_labels[tid] = label

    # Merge overrides onto the legacy defaults (per key), so a partial override dict
    # only restyles the tracks it names and every other track keeps its default
    # volume-driven styling. With no override dicts this is byte-for-byte the legacy
    # output (each merge is just the defaults).
    return _emit_tree_svg(
        nodes,
        edges,
        labels={**default_labels, **(labels or {})},
        colors={**default_colors, **(colors or {})},
        flags={**default_flags, **(flags or {})},
        width=width,
        height=height,
        title=f"Lineage Tree #{root}",
    )


def render_all_trees_svg(
    graph: dict[int, list[int]],
    track_data: np.ndarray,
    tree_width: int = 400,
    tree_height: int = 500,
    volumes: dict[int, float] | None = None,
    cols: int = 4,
    *,
    labels: dict[int, str] | None = None,
    colors: dict[int, str] | None = None,
    flags: dict[int, str] | None = None,
) -> str:
    """Render all lineage trees into a single combined SVG.

    Each cell is one :func:`render_tree_svg`; the optional ``labels``/``colors``/
    ``flags`` dicts (keyed by ``track_id`` across the whole forest) are passed
    through unchanged so per-track styling spans all trees. With none supplied the
    combined SVG is byte-for-byte identical to the legacy output.
    """
    roots = _get_all_roots(graph)
    if not roots:
        return ""

    rows = math.ceil(len(roots) / cols)
    total_w = tree_width * min(cols, len(roots))
    total_h = tree_height * rows

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}">')
    parts.append(f'<rect width="{total_w}" height="{total_h}" fill="white"/>')

    for idx, root in enumerate(roots):
        row = idx // cols
        col = idx % cols
        ox = col * tree_width
        oy = row * tree_height
        inner = render_tree_svg(
            graph,
            track_data,
            root,
            volumes=volumes,
            width=tree_width,
            height=tree_height,
            labels=labels,
            colors=colors,
            flags=flags,
        )
        if inner:
            # Strip outer <svg> and </svg> tags, wrap in <g transform>
            inner_body = inner.split("\n")
            # Skip first two lines (<svg> and <rect>) and last line (</svg>)
            body_lines = inner_body[2:-1]
            parts.append(f'<g transform="translate({ox},{oy})">')
            # Add per-cell background
            parts.append(f'<rect width="{tree_width}" height="{tree_height}" fill="white" stroke="#ddd"/>')
            parts.extend(body_lines)
            parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Qt Widget (lazy imports — only resolved when LineageTreeWidget() is called)
# ---------------------------------------------------------------------------


class LineageTreeWidget:
    """Factory that lazily builds a QWidget subclass on first instantiation."""

    _widget_cls = None

    def __new__(cls, state, parent=None):
        if cls._widget_cls is None:
            cls._widget_cls = _make_widget_class()
        return cls._widget_cls(state, parent)


def _make_widget_class():
    """Build and return the real QWidget subclass with deferred imports."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from qtpy.QtCore import QSize
    from qtpy.QtWidgets import (
        QFileDialog,
        QHBoxLayout,
        QMessageBox,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

    class _Impl(QWidget):
        def __init__(self, state, parent=None):
            super().__init__(parent)
            self._state = state
            self._current_root = None
            self._current_track_id = None
            self._nodes: dict[int, tuple[float, float, float, float]] = {}
            self._edges: list[tuple[int, int]] = []
            self._pick_artists = []

            # Allow resizing when floated
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

            self._fig = Figure(figsize=(5, 8), dpi=100, layout=None)
            self._fig.set_facecolor("#2b2b2b")
            self._ax = self._fig.add_subplot(111)
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._canvas.mpl_connect("pick_event", self._on_pick)

            btn_export_selected = QPushButton("Export Selected Lineage SVG")
            btn_export_selected.clicked.connect(self._export_selected_svg)
            btn_export_all = QPushButton("Export All Lineages (individual)")
            btn_export_all.clicked.connect(self._export_all_svgs)
            btn_export_combined = QPushButton("Export All Lineages (combined)")
            btn_export_combined.clicked.connect(self._export_combined_svg)

            btn_export_subtree = QPushButton("Export Subtree SVG")
            btn_export_subtree.clicked.connect(self._export_subtree_svg)

            btn_layout = QHBoxLayout()
            btn_layout.addWidget(btn_export_selected)
            btn_layout.addWidget(btn_export_subtree)
            btn_row2 = QHBoxLayout()
            btn_row2.addWidget(btn_export_all)
            btn_row2.addWidget(btn_export_combined)

            main_layout = QVBoxLayout()
            main_layout.addWidget(self._canvas, stretch=1)
            main_layout.addLayout(btn_layout)
            main_layout.addLayout(btn_row2)
            self.setLayout(main_layout)

            self._clear_plot()

        def sizeHint(self):  # noqa: N802
            return QSize(500, 800)

        def minimumSizeHint(self):  # noqa: N802
            return QSize(300, 400)

        def _clear_plot(self):
            self._ax.clear()
            self._ax.set_facecolor("#2b2b2b")
            self._ax.set_title(
                "Select a track and enable\n'Show Lineage Tree'",
                color="white",
                fontsize=10,
            )
            self._ax.tick_params(colors="white")
            for spine in self._ax.spines.values():
                spine.set_color("white")
            self._canvas.draw_idle()

        def show_tree(self, track_id: int):
            """Draw the lineage tree containing the given track."""
            graph = getattr(self._state, "original_track_graph", {}) or {}
            track_data = self._state.current_track_data
            if track_data is None or not graph:
                self._clear_plot()
                return
            root = _find_root(graph, track_id)
            self._current_root = root
            self._current_track_id = track_id
            self._nodes, self._edges = layout_tree(graph, track_data, root)

            # Load volume data from JSON
            self._volumes = {}
            mask_dir = getattr(self._state, "mask_dir", "")
            scene_id = getattr(self._state, "current_scene_id", "")
            voxel_size = getattr(self._state, "voxel_size", (1.0, 1.0, 1.0))
            # Zarr sources leave mask_dir empty and publish the resolved path instead.
            json_path = getattr(self._state, "current_tracking_json_path", None)
            if not json_path and mask_dir and scene_id:
                json_path = os.path.join(mask_dir, scene_id, "tracking_data.json")
            if json_path:
                self._volumes = load_track_volumes(json_path, voxel_size)

            self._draw(track_id)

        def _draw(self, highlight_id: int | None = None):
            ax = self._ax
            ax.clear()
            ax.set_facecolor("#2b2b2b")
            self._pick_artists = []

            if not self._nodes:
                self._clear_plot()
                return

            for tid, (x, t_start, t_end, gen) in self._nodes.items():
                color = "#ffcc00" if tid == highlight_id else f"C{gen % 10}"
                lw = 4 if tid == highlight_id else 2
                ax.plot(
                    [x, x],
                    [t_start, t_end],
                    color=color,
                    linewidth=lw,
                    solid_capstyle="round",
                )
                txt = ax.text(
                    x,
                    t_start - 1,
                    str(tid),
                    fontsize=8,
                    color=color,
                    ha="center",
                    va="bottom",
                    fontweight="bold" if tid == highlight_id else "normal",
                    picker=True,
                )
                txt._track_id = tid  # noqa: SLF001
                self._pick_artists.append(txt)

            for parent_id, child_id in self._edges:
                if parent_id in self._nodes and child_id in self._nodes:
                    px, _, pt_end, _ = self._nodes[parent_id]
                    cx, ct_start, _, _ = self._nodes[child_id]
                    ax.plot(
                        [px, cx],
                        [pt_end, pt_end],
                        color="#666666",
                        linewidth=1,
                        linestyle="--",
                    )
                    if abs(ct_start - pt_end) > 0.5:
                        ax.plot(
                            [cx, cx],
                            [pt_end, ct_start],
                            color="#666666",
                            linewidth=1,
                            linestyle="--",
                        )

            ax.set_ylabel("Timepoint", color="white", fontsize=9)
            ax.tick_params(colors="white", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#555555")
            ax.set_xticks([])
            ax.invert_yaxis()

            root = self._current_root
            title = f"Lineage #{root}"
            if highlight_id is not None and highlight_id != root:
                title += f"  (Track {highlight_id})"
            ax.set_title(title, color="white", fontsize=10)

            try:
                self._fig.tight_layout()
            except Exception:
                pass  # Suppress "axes sizes collapsed to zero" on initial empty render
            self._canvas.draw_idle()

        def _on_pick(self, event):
            """Handle click on a tree node — select track and navigate viewer."""
            tid = getattr(event.artist, "_track_id", None)
            if tid is None:
                return
            print(f"[INFO] Lineage tree: clicked track {tid}")
            state = self._state

            # Update track filter widget
            if state.track_filter_widget is not None:
                state.track_filter_widget.track_id.value = str(tid)
                state.track_filter_widget.show_selected.value = True

            # Navigate viewer to the first timepoint of this track
            self._navigate_to_track(tid)

            self._current_track_id = tid
            self._draw(highlight_id=tid)

        def _navigate_to_track(self, track_id: int):
            """Navigate napari viewer to the first timepoint of a track."""
            state = self._state
            viewer = state.viewer
            track_data = state.current_track_data
            if viewer is None or track_data is None:
                return

            mask = track_data[:, 0].astype(int) == track_id
            if not np.any(mask):
                return
            points = track_data[mask]  # [track_id, t, z, y, x]

            # Go to the first timepoint of this track
            t_first_idx = np.argmin(points[:, 1])
            _, t, z, y, x = points[t_first_idx]

            try:
                # Get voxel scale to convert to world coordinates
                # dims.set_point expects world coords; track data is in voxel coords
                voxel_size = getattr(state, "voxel_size", (1.0, 1.0, 1.0))
                z_scale, y_scale, x_scale = voxel_size

                ndisplay = viewer.dims.ndisplay
                if ndisplay == 2:
                    viewer.dims.set_point(0, int(t))  # time (scale=1)
                    viewer.dims.set_point(1, z * z_scale)  # z in world coords
                elif ndisplay == 3:
                    viewer.dims.set_point(0, int(t))

                # The mask highlight is handled by the shared select_track_at_timepoint
                # routine (driven from _on_pick -> track-filter Branch A/B), which
                # targets the TRACKED labels layer specifically — the old loop here
                # could grab a "… masks" segmentation layer (value=object_id) and
                # highlight the wrong cell, so it is intentionally not done here.

                # Reset camera to fit the data, then it will show the current slice
                viewer.reset_view()

                print(f"[INFO] Navigated to track {track_id}: t={int(t)}, z={z:.0f}, y={y:.0f}, x={x:.0f}")
            except Exception as e:
                print(f"[DEBUG] Navigation failed: {e}")

        def _get_graph_and_data(self):
            graph = getattr(self._state, "original_track_graph", {}) or {}
            return graph, self._state.current_track_data

        def _get_volumes(self) -> dict[int, float]:
            """Load track volumes from JSON (cached from show_tree if available)."""
            if hasattr(self, "_volumes") and self._volumes:
                return self._volumes
            state = self._state
            mask_dir = getattr(state, "mask_dir", "")
            scene_id = getattr(state, "current_scene_id", "")
            voxel_size = getattr(state, "voxel_size", (1.0, 1.0, 1.0))
            # Zarr sources leave mask_dir empty and publish the resolved path instead.
            json_path = getattr(state, "current_tracking_json_path", None)
            if not json_path and mask_dir and scene_id:
                json_path = os.path.join(mask_dir, scene_id, "tracking_data.json")
            if json_path:
                return load_track_volumes(json_path, voxel_size)
            return {}

        def _get_default_export_dir(self) -> str:
            """Build default export path: project_root/lineage_trees/position_name."""
            state = self._state
            mask_dir = getattr(state, "mask_dir", "")
            scene_id = getattr(state, "current_scene_id", "")
            if mask_dir:
                project_root = Path(mask_dir).parent
            else:
                project_root = Path.cwd()
            export_dir = project_root / "lineage_trees"
            if scene_id:
                export_dir = export_dir / scene_id
            export_dir.mkdir(parents=True, exist_ok=True)
            return str(export_dir)

        def _export_selected_svg(self):
            """Export the full lineage tree (from root) as SVG."""
            graph, track_data = self._get_graph_and_data()
            if track_data is None or self._current_root is None:
                QMessageBox.information(
                    self,
                    "No tree",
                    "Select a track and enable 'Show Lineage Tree' first.",
                )
                return
            default_dir = self._get_default_export_dir()
            default_path = os.path.join(default_dir, f"lineage_{self._current_root}.svg")
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export Full Lineage SVG",
                default_path,
                "SVG Files (*.svg)",
            )
            if filename:
                vols = self._get_volumes()
                svg = render_tree_svg(graph, track_data, self._current_root, volumes=vols)
                Path(filename).write_text(svg, encoding="utf-8")
                print(f"[INFO] Saved full lineage SVG: {filename}")

        def _export_subtree_svg(self):
            """Export only the selected track + its descendants as SVG."""
            graph, track_data = self._get_graph_and_data()
            tid = self._current_track_id
            if track_data is None or tid is None:
                QMessageBox.information(
                    self,
                    "No track selected",
                    "Click a track node in the tree first.",
                )
                return
            default_dir = self._get_default_export_dir()
            default_path = os.path.join(default_dir, f"subtree_{tid}.svg")
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export Subtree SVG",
                default_path,
                "SVG Files (*.svg)",
            )
            if filename:
                vols = self._get_volumes()
                svg = render_tree_svg(graph, track_data, tid, volumes=vols)
                Path(filename).write_text(svg, encoding="utf-8")
                print(f"[INFO] Saved subtree SVG (root={tid}): {filename}")

        def _export_all_svgs(self):
            graph, track_data = self._get_graph_and_data()
            if track_data is None or not graph:
                QMessageBox.information(self, "No data", "Load a scene with tracking data first.")
                return
            default_dir = os.path.join(self._get_default_export_dir(), "all_individual_lineages")
            Path(default_dir).mkdir(parents=True, exist_ok=True)
            folder = QFileDialog.getExistingDirectory(
                self,
                "Select folder for individual SVG export",
                default_dir,
            )
            if not folder:
                return
            roots = _get_all_roots(graph)
            if not roots:
                QMessageBox.information(self, "No lineage", "No lineage relationships found.")
                return
            vols = self._get_volumes()
            count = 0
            for root in roots:
                svg = render_tree_svg(graph, track_data, root, volumes=vols)
                if svg:
                    path = os.path.join(folder, f"lineage_{root}.svg")
                    Path(path).write_text(svg, encoding="utf-8")
                    count += 1
            QMessageBox.information(
                self,
                "Export complete",
                f"Saved {count} individual lineage SVGs to:\n{folder}",
            )
            print(f"[INFO] Exported {count} lineage SVGs to {folder}")

        def _export_combined_svg(self):
            graph, track_data = self._get_graph_and_data()
            if track_data is None or not graph:
                QMessageBox.information(self, "No data", "Load a scene with tracking data first.")
                return
            default_dir = os.path.join(self._get_default_export_dir(), "all_combined_lineages")
            Path(default_dir).mkdir(parents=True, exist_ok=True)
            default_path = os.path.join(default_dir, "all_lineages_combined.svg")
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export Combined Lineage SVG",
                default_path,
                "SVG Files (*.svg)",
            )
            if not filename:
                return
            roots = _get_all_roots(graph)
            if not roots:
                QMessageBox.information(self, "No lineage", "No lineage relationships found.")
                return
            vols = self._get_volumes()
            svg = render_all_trees_svg(graph, track_data, volumes=vols)
            Path(filename).write_text(svg, encoding="utf-8")
            print(f"[INFO] Saved combined lineage SVG ({len(roots)} trees): {filename}")
            QMessageBox.information(
                self,
                "Export complete",
                f"Saved {len(roots)} lineage trees to:\n{filename}",
            )

    return _Impl
