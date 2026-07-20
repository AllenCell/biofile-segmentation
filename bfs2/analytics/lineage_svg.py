"""Analytics-side lineage SVG export (labeled / class-colored / failure-badged).

The Data Viewer's lineage QC export needs the *full* lineage tree as a labeled
SVG, but the Dash side has only the graph-derived layout (``lineage_layout``)
and per-track metrics — NOT the napari ``track_data`` ndarray that
:func:`bfs2.visualization.lineage_tree.layout_tree` consumes. So this module
adapts ``(layout, time_spans)`` into the ``nodes``/``edges`` shape the shared
SVG drawing primitive expects and calls
:func:`bfs2.visualization.lineage_tree._emit_tree_svg` — reusing the renderer
(no new SVG/HTML dependency) while sourcing the layout from analytics.

It also provides the two color maps the QC export uses: a stable palette per
predicted class (:func:`class_color_map`) and a fixed palette per failure mode
(:func:`failure_mode_color_map`).
"""

from __future__ import annotations

__all__ = [
    "class_color_map",
    "failure_mode_color_map",
    "render_lineage_qc_svg",
]

# A stable, color-blind-friendly cycle for predicted classes. Cycled in the order
# classes are first seen so a given class -> color mapping is deterministic for a
# fixed class ordering.
_CLASS_PALETTE = (
    "#4477aa",  # blue
    "#ee6677",  # red
    "#228833",  # green
    "#ccbb44",  # yellow
    "#66ccee",  # cyan
    "#aa3377",  # purple
    "#bbbbbb",  # grey
    "#ee8866",  # orange
)

# Fixed palette per failure mode (the §6 vocabulary). Modes share the renderer's
# QC-badge convention; the color additionally tints the track bar so the dominant
# failure reads at a glance. ``"none"`` is intentionally absent (no styling).
_FAILURE_MODE_COLORS = {
    "merge_undersegmentation": "#cc3311",
    "split_oversegmentation": "#ee7733",
    "continuation_relabel": "#ee3377",
    "volume_conservation_violation": "#9933cc",
    "weak_link_high_cost": "#bb5500",
    "ambiguous_candidates": "#0077bb",
    "gate_violation": "#33bb44",
}


def class_color_map(classes: list[str]) -> dict[str, str]:
    """Map each predicted class label to a stable hex color.

    Classes are assigned colors from :data:`_CLASS_PALETTE` in the order they are
    first seen (duplicates ignored), wrapping around the palette when there are
    more classes than colors. ``None``/empty labels are skipped. The mapping is
    deterministic for a fixed input ordering, so the same class always gets the
    same color within one export.
    """
    mapping: dict[str, str] = {}
    for cls in classes:
        if cls is None:
            continue
        key = str(cls)
        if not key or key in mapping:
            continue
        mapping[key] = _CLASS_PALETTE[len(mapping) % len(_CLASS_PALETTE)]
    return mapping


def failure_mode_color_map() -> dict[str, str]:
    """Return the fixed ``failure_mode -> hex color`` palette (the §6 vocabulary).

    ``"none"`` is omitted (an unflagged track keeps its default styling). Returns a
    fresh copy so callers can mutate it without affecting the module-level table.
    """
    return dict(_FAILURE_MODE_COLORS)


def render_lineage_qc_svg(
    graph: dict[int, list[int]],
    layout: dict[int, tuple[float, float]],
    time_spans: dict[int, tuple[int, int]],
    *,
    labels: dict[int, str] | None = None,
    colors: dict[int, str] | None = None,
    flags: dict[int, str] | None = None,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """Render the full lineage tree as a labeled QC SVG from analytics layout.

    Adapts the graph-only ``layout`` (``track_id -> (x, generation)`` from
    :func:`bfs2.analytics.lineage.lineage_layout`) plus ``time_spans``
    (``track_id -> (t_start, t_end)`` from
    :func:`bfs2.analytics.lineage.load_track_time_spans`) into the
    ``nodes``/``edges`` shape and draws it via the shared
    :func:`bfs2.visualization.lineage_tree._emit_tree_svg`.

    A node's vertical extent is its real timepoint span when present; tracks
    missing from ``time_spans`` fall back to a one-generation-tall bar
    (``gen .. gen + 0.8``), mirroring ``build_lineage_tree_figure``'s
    ``_y_top_bottom``. ``edges`` are every ``(parent, child)`` link in ``graph``
    whose endpoints both have a layout position.

    ``labels``/``colors``/``flags`` (keyed by ``track_id``) are passed straight to
    the renderer: ``colors`` typically comes from :func:`class_color_map` keyed by
    predicted class, and ``flags`` from the failure-mode classifier (a non-empty
    mode string badges + thickens the bar). Returns the SVG string, or ``""`` for
    an empty ``layout``.

    ``width``/``height`` default to ``None``, in which case the canvas is auto-sized
    via :func:`bfs2.visualization.lineage_tree._auto_svg_size` so a real tree (hundreds
    or thousands of leaves) gets legible per-leaf spacing instead of collapsing onto a
    fixed 1200×800 canvas. Pass explicit values to override.
    """
    from bfs2.visualization.lineage_tree import _auto_svg_size, _emit_tree_svg

    if not layout:
        return ""

    spans = {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}

    nodes: dict[int, tuple[float, float, float, float]] = {}
    for tid, (x, gen) in layout.items():
        t = int(tid)
        if t in spans:
            t_start, t_end = float(spans[t][0]), float(spans[t][1])
        else:
            # Generation-row fallback (matches build_lineage_tree_figure).
            t_start, t_end = float(gen), float(gen) + 0.8
        nodes[t] = (float(x), t_start, t_end, float(gen))

    edges: list[tuple[int, int]] = []
    for child, parents in graph.items():
        c = int(child)
        if c not in nodes:
            continue
        for parent in parents:
            p = int(parent)
            if p in nodes:
                edges.append((p, c))

    auto_w, auto_h = _auto_svg_size(nodes)
    return _emit_tree_svg(
        nodes,
        edges,
        labels=labels,
        colors=colors,
        flags=flags,
        width=width if width is not None else auto_w,
        height=height if height is not None else auto_h,
        title="Lineage QC",
    )
