"""Unit tests for the analytics-side lineage QC SVG (bfs2.analytics.lineage_svg).

Covers §5.6: ``render_lineage_qc_svg`` adapting ``(graph, layout, time_spans)``
into the shared renderer, plus the ``class_color_map`` /
``failure_mode_color_map`` palettes.
"""

from __future__ import annotations

import re

import pytest

from bfs2.analytics.lineage import lineage_layout
from bfs2.analytics.lineage_svg import (
    class_color_map,
    failure_mode_color_map,
    render_lineage_qc_svg,
)


def _svg_canvas_size(svg: str) -> tuple[int, int]:
    """Pull the (width, height) attributes off the opening <svg> tag."""
    m = re.search(r'<svg[^>]*\bwidth="(\d+)"[^>]*\bheight="(\d+)"', svg)
    assert m is not None, "no <svg width=.. height=..> tag"
    return int(m.group(1)), int(m.group(2))


def _bar_x_positions(svg: str) -> list[float]:
    """Return the x of each vertical track-bar (x1==x2 stroke line), sorted."""
    xs = []
    for x1, y1, x2, y2 in re.findall(
        r'<line x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)" stroke=',
        svg,
    ):
        if x1 == x2 and y1 != y2:  # vertical line -> a track bar, not an edge
            xs.append(float(x1))
    return sorted(xs)


def _chain_graph(n: int) -> tuple[dict[int, list[int]], dict[int, tuple[int, int]]]:
    """A root that fans out to ``n`` leaf children (n distinct leaf x-positions)."""
    graph = {i: [0] for i in range(1, n + 1)}
    spans = {0: (0, 1)}
    spans.update(dict.fromkeys(range(1, n + 1), (1, 2)))
    return graph, spans


# Division: 10 -> 11, 12 ; 11 -> 13. (graph is child -> [parents])
_GRAPH = {11: [10], 12: [10], 13: [11]}
_SPANS = {10: (0, 3), 11: (4, 7), 12: (4, 9), 13: (8, 11)}


# ---------------------------------------------------------------------------
# class_color_map
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_class_color_map_assigns_distinct_colors_per_class():
    """Each distinct class gets a distinct color from the palette."""
    cmap = class_color_map(["epithelial", "mesenchymal", "dividing"])
    assert set(cmap) == {"epithelial", "mesenchymal", "dividing"}
    assert len(set(cmap.values())) == 3


@pytest.mark.unit
def test_class_color_map_is_deterministic_and_dedups():
    """Repeated classes map to the same color; ordering drives assignment."""
    a = class_color_map(["x", "y", "x", "y"])
    b = class_color_map(["x", "y"])
    assert a == b
    assert a["x"] != a["y"]


@pytest.mark.unit
def test_class_color_map_skips_none_and_empty():
    """None and empty-string labels are ignored."""
    cmap = class_color_map([None, "", "real"])  # type: ignore[list-item]
    assert list(cmap) == ["real"]


@pytest.mark.unit
def test_class_color_map_wraps_palette_when_more_classes_than_colors():
    """More classes than palette colors wraps without crashing; all mapped."""
    classes = [f"c{i}" for i in range(20)]
    cmap = class_color_map(classes)
    assert len(cmap) == 20
    assert all(v.startswith("#") for v in cmap.values())


# ---------------------------------------------------------------------------
# failure_mode_color_map
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_failure_mode_color_map_covers_modes_and_omits_none():
    """The map carries the §6 failure modes and never the 'none' sentinel."""
    fmap = failure_mode_color_map()
    assert "merge_undersegmentation" in fmap
    assert "continuation_relabel" in fmap
    assert "none" not in fmap
    assert all(v.startswith("#") for v in fmap.values())


@pytest.mark.unit
def test_failure_mode_color_map_returns_a_fresh_copy():
    """Mutating the returned dict does not corrupt the module-level table."""
    first = failure_mode_color_map()
    first["merge_undersegmentation"] = "#000000"
    second = failure_mode_color_map()
    assert second["merge_undersegmentation"] != "#000000"


# ---------------------------------------------------------------------------
# render_lineage_qc_svg
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_render_lineage_qc_svg_empty_layout_returns_empty():
    """An empty layout yields an empty string."""
    assert render_lineage_qc_svg({}, {}, {}) == ""


@pytest.mark.unit
def test_render_lineage_qc_svg_emits_document_with_qc_title():
    """A real layout renders an <svg> document titled 'Lineage QC'."""
    layout = lineage_layout(_GRAPH)
    svg = render_lineage_qc_svg(_GRAPH, layout, _SPANS)
    assert svg.startswith("<svg")
    assert svg.endswith("</svg>")
    assert "Lineage QC" in svg


@pytest.mark.unit
def test_render_lineage_qc_svg_uses_timepoint_axis_ticks_from_spans():
    """Timepoint tick labels (T0..T11) come from the supplied spans."""
    layout = lineage_layout(_GRAPH)
    svg = render_lineage_qc_svg(_GRAPH, layout, _SPANS)
    # Ticks step over the t=0..11 range (step=2): T0, T2, ... T10.
    assert ">T0<" in svg
    assert ">T10<" in svg


@pytest.mark.unit
def test_render_lineage_qc_svg_generation_fallback_when_no_spans():
    """Tracks without a span fall back to a generation-row bar (still renders)."""
    layout = lineage_layout(_GRAPH)
    svg = render_lineage_qc_svg(_GRAPH, layout, {})
    assert svg.startswith("<svg")
    # All four tracks are still drawn as bars (one stroke line each, plus edges).
    assert svg.count("stroke-width=") >= 4


@pytest.mark.unit
def test_render_lineage_qc_svg_applies_class_colors_and_failure_flags():
    """Class colors tint bars and failure flags draw QC badges."""
    layout = lineage_layout(_GRAPH)
    colors = dict.fromkeys(layout, "#4477aa")
    flags = {13: "split_oversegmentation"}
    svg = render_lineage_qc_svg(_GRAPH, layout, _SPANS, colors=colors, flags=flags)
    assert 'stroke="#4477aa"' in svg
    assert "<circle" in svg  # failure-mode badge


@pytest.mark.unit
def test_render_lineage_qc_svg_custom_labels_render():
    """Per-track labels (e.g. track id + class + volume) are rendered."""
    layout = lineage_layout(_GRAPH)
    labels = {10: "T10 epithelial 500µm³"}
    svg = render_lineage_qc_svg(_GRAPH, layout, _SPANS, labels=labels)
    assert "T10 epithelial 500µm³" in svg


@pytest.mark.unit
def test_render_lineage_qc_svg_draws_division_edges():
    """Division links between positioned parents and children are drawn dashed."""
    layout = lineage_layout(_GRAPH)
    svg = render_lineage_qc_svg(_GRAPH, layout, _SPANS)
    assert 'stroke-dasharray="4,2"' in svg


# ---------------------------------------------------------------------------
# Auto-sizing default (overlap fix)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_render_lineage_qc_svg_canvas_grows_with_many_leaves():
    """With many leaves the auto-sized canvas is far wider than the small default."""
    graph_small, spans_small = _chain_graph(3)
    graph_big, spans_big = _chain_graph(300)
    svg_small = render_lineage_qc_svg(graph_small, lineage_layout(graph_small), spans_small)
    svg_big = render_lineage_qc_svg(graph_big, lineage_layout(graph_big), spans_big)
    w_small, _ = _svg_canvas_size(svg_small)
    w_big, _ = _svg_canvas_size(svg_big)
    assert w_big > w_small
    assert w_big > 3000  # ~300 leaves * ~28px pitch


@pytest.mark.unit
def test_render_lineage_qc_svg_node_x_positions_are_spaced_apart():
    """Auto-sizing keeps adjacent leaf bars from collapsing onto each other."""
    graph, spans = _chain_graph(200)
    svg = render_lineage_qc_svg(graph, lineage_layout(graph), spans)
    xs = _bar_x_positions(svg)
    gaps = sorted(b - a for a, b in zip(xs, xs[1:], strict=False))
    # Leaves are the bulk of the bars and must be legibly spaced (~28px pitch). The
    # single centered root node sits between two leaves and halves one gap, so assert
    # on the median rather than the min.
    median_gap = gaps[len(gaps) // 2]
    assert median_gap >= 24.0


@pytest.mark.unit
def test_render_lineage_qc_svg_respects_explicit_width_height():
    """Passing explicit width/height overrides auto-sizing (backward compatible)."""
    layout = lineage_layout(_GRAPH)
    svg = render_lineage_qc_svg(_GRAPH, layout, _SPANS, width=1200, height=800)
    assert _svg_canvas_size(svg) == (1200, 800)
